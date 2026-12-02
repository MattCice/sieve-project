"""
Tests for the ancestry-stratified null permutation in ``create_null_baseline``.

The synthetic cohort has case probability depending on PC1, so labels carry an
ancestry signal that a stratified permutation must preserve while an
unrestricted permutation destroys it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import create_null_baseline as cnb
from src.data.covariates import compute_file_sha256
from src.data.vcf_parser import SampleVariants, VariantRecord

N_SAMPLES = 400
N_PCS = 3
N_STRATA = 10

STRATIFIED_METADATA_KEYS = {
    'permutation', 'num_pcs', 'n_strata', 'pc_map', 'pc_map_sha256',
    'propensity_auc_original', 'propensity_auc_permuted', 'strata_case_counts',
}


def _write_cohort(tmp_path: Path, n_samples: int = N_SAMPLES, seed: int = 0):
    """Write a preprocessed-style .pt and a matching PC map; return both paths."""
    rng = np.random.default_rng(seed)
    pcs = rng.normal(size=(n_samples, N_PCS))
    p_case = 1.0 / (1.0 + np.exp(-1.5 * pcs[:, 0]))
    labels = (rng.random(n_samples) < p_case).astype(int)

    variant = VariantRecord(chrom='1', pos=100, ref='A', alt='T', gene='GENE1',
                            consequence='missense_variant', genotype=1,
                            annotations={})
    samples = [SampleVariants(f'S{i}', label=int(labels[i]), variants=[variant])
               for i in range(n_samples)]

    data_path = tmp_path / 'input.pt'
    torch.save({'samples': samples, 'metadata': {'genome_build': 'GRCh37'}}, data_path)

    pc_path = tmp_path / 'pcs.tsv'
    lines = ['sample_id\t' + '\t'.join(f'PC{k + 1}' for k in range(N_PCS))]
    for i in range(n_samples):
        lines.append(f'S{i}\t' + '\t'.join(f'{v:.6f}' for v in pcs[i]))
    pc_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return data_path, pc_path, labels


def _stratify(pc_path, n_strata=N_STRATA):
    return {'pc_map': str(pc_path), 'num_pcs': N_PCS, 'n_strata': n_strata}


def _run(tmp_path, data_path, pc_path, seed=42, name='out.pt', n_strata=N_STRATA):
    out = tmp_path / name
    cnb.create_single_permutation(str(data_path), str(out), seed,
                                  stratify=_stratify(pc_path, n_strata))
    return torch.load(out, weights_only=False)


def _labels_of(data) -> np.ndarray:
    return np.array([s.label for s in data['samples']])


def test_case_counts_per_stratum_are_preserved(tmp_path):
    data_path, pc_path, labels = _write_cohort(tmp_path)
    permuted = _labels_of(_run(tmp_path, data_path, pc_path))

    # Strata depend only on the original labels and PCs, so recompute them
    # independently of the permutation code path.
    ids = [f'S{i}' for i in range(N_SAMPLES)]
    strata = cnb._estimate_strata(labels, ids, str(pc_path), N_PCS, N_STRATA)['strata']
    for stratum in np.unique(strata):
        mask = strata == stratum
        assert permuted[mask].sum() == labels[mask].sum()


def test_propensity_auc_is_preserved(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    meta = _run(tmp_path, data_path, pc_path)['_null_baseline_metadata']
    assert abs(meta['propensity_auc_original'] - meta['propensity_auc_permuted']) < 0.05


def test_total_case_count_is_unchanged(tmp_path):
    data_path, pc_path, labels = _write_cohort(tmp_path)
    permuted = _labels_of(_run(tmp_path, data_path, pc_path))
    assert permuted.sum() == labels.sum()
    assert not np.array_equal(permuted, labels)


def test_same_seed_gives_identical_labels(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    first = _labels_of(_run(tmp_path, data_path, pc_path, seed=7, name='a.pt'))
    second = _labels_of(_run(tmp_path, data_path, pc_path, seed=7, name='b.pt'))
    other = _labels_of(_run(tmp_path, data_path, pc_path, seed=8, name='c.pt'))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_sample_missing_from_pc_map_raises(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    lines = pc_path.read_text(encoding='utf-8').splitlines()
    pc_path.write_text('\n'.join(l for l in lines if not l.startswith('S17\t')) + '\n',
                       encoding='utf-8')
    with pytest.raises(ValueError, match=r"1 samples are missing .*S17"):
        _run(tmp_path, data_path, pc_path)


def test_pc_headers_are_matched_like_the_training_loader(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    reference = _labels_of(_run(tmp_path, data_path, pc_path, seed=3, name='ref.pt'))
    lines = pc_path.read_text(encoding='utf-8').splitlines()
    lines[0] = 'sample_id\t' + '\t'.join(f' pc{k + 1} ' for k in range(N_PCS))
    pc_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    relabelled = _labels_of(_run(tmp_path, data_path, pc_path, seed=3, name='low.pt'))
    assert np.array_equal(reference, relabelled)


def test_duplicate_sample_in_pc_map_raises(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    lines = pc_path.read_text(encoding='utf-8').splitlines()
    pc_path.write_text('\n'.join(lines + [lines[1]]) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match="duplicate sample_id"):
        _run(tmp_path, data_path, pc_path)


def test_single_class_stratum_raises(tmp_path):
    # 20 samples in 10 strata of 2: at most 4 strata can hold both classes.
    data_path, pc_path, labels = _write_cohort(tmp_path, n_samples=20, seed=3)
    assert 0 < labels.sum() < 20
    with pytest.raises(ValueError, match="smaller --n-strata"):
        _run(tmp_path, data_path, pc_path, n_strata=10)


@pytest.mark.parametrize('argv', [
    ['--stratify-pc-map', 'pcs.tsv'],
    ['--stratify-num-pcs', '3'],
])
def test_only_one_stratify_option_raises(tmp_path, monkeypatch, argv):
    data_path, _, _ = _write_cohort(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['create_null_baseline.py', '--input',
                                      str(data_path), '--output',
                                      str(tmp_path / 'o.pt'), *argv])
    with pytest.raises(ValueError, match="must be given together"):
        cnb.main()


def test_unrestricted_default_is_unchanged(tmp_path):
    data_path, _, labels = _write_cohort(tmp_path)
    out = tmp_path / 'plain.pt'
    cnb.create_single_permutation(str(data_path), str(out), seed=42)
    result = torch.load(out, weights_only=False)

    # Reference: the original unrestricted algorithm, written out directly.
    reference = labels[np.random.default_rng(42).permutation(N_SAMPLES)]
    assert np.array_equal(_labels_of(result), reference)
    assert result['_null_baseline_metadata']['permutation'] == 'unrestricted'
    stratified_only = STRATIFIED_METADATA_KEYS - {'permutation'}
    assert stratified_only.isdisjoint(result['_null_baseline_metadata'])


def test_stratified_metadata_contains_all_keys(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    meta = _run(tmp_path, data_path, pc_path)['_null_baseline_metadata']
    assert STRATIFIED_METADATA_KEYS <= set(meta)
    assert meta['permutation'] == 'within strata of PC-based case propensity'
    assert meta['num_pcs'] == N_PCS
    assert meta['n_strata'] == N_STRATA
    assert meta['pc_map'] == str(pc_path.resolve())
    assert meta['pc_map_sha256'] == compute_file_sha256(pc_path)
    assert sum(row[1] for row in meta['strata_case_counts']) == N_SAMPLES


def test_output_structure_matches_unrestricted(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    plain = tmp_path / 'plain.pt'
    cnb.create_single_permutation(str(data_path), str(plain), seed=1)
    stratified = _run(tmp_path, data_path, pc_path, seed=1)
    assert set(stratified) == set(torch.load(plain, weights_only=False))


def test_multiple_permutations_reuse_strata(tmp_path):
    data_path, pc_path, _ = _write_cohort(tmp_path)
    out_dir = tmp_path / 'perms'
    cnb.create_multiple_permutations(str(data_path), str(out_dir), n_permutations=2,
                                     base_seed=5, stratify=_stratify(pc_path))
    first = torch.load(out_dir / 'preprocessed_NULL_perm0.pt', weights_only=False)
    second = torch.load(out_dir / 'preprocessed_NULL_perm1.pt', weights_only=False)
    assert (first['_null_baseline_metadata']['propensity_auc_original']
            == second['_null_baseline_metadata']['propensity_auc_original'])
    assert not np.array_equal(_labels_of(first), _labels_of(second))
