def mask_region(seq, start, end):
    """Replace seq[start:end] with 'X' (unknown residue), keeping the length."""
    return seq[:start] + "X" * (end - start) + seq[end:]


def make_conditions(seq, width=50):
    """The original sequence and three masked variants (N-terminus, internal block, C-terminus)."""
    n = len(seq)
    return {
        "original": seq,
        "n_term_masked": mask_region(seq, 0, width),
        "internal_masked": mask_region(seq, 100, 100 + width),
        "c_term_masked": mask_region(seq, n - width, n),
    }
