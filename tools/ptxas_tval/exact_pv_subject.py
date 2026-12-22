"""Fail-closed identity of the PTX subject proofs/ExactPvPtxLaunch.v is about.

This pin binds every instruction, operand, and declaration, rather than just
the occurrence of an opcode. It says which text this is; what the text
computes is that file's theorem, under proofs/PtxSubset.v's semantics.
tests/exact_pv_certificate.rs checks that the pin is the hash of the text in
proofs/ExactPvPtx.v, so a new pin needs a new proof, not a review. Comments
and whitespace are excluded from the hash.
"""
import hashlib
from pathlib import Path
if __package__:
    from . import ptxsource
else:
    import ptxsource


def require_proved_subject(source):
    try:
        text = source.decode('utf-8') if isinstance(source, bytes) else source
        expected = Path(__file__).with_name('exact_pv_subject.sha256').read_text().strip()
    except (UnicodeError, OSError) as error:
        raise ValueError(f'cannot identify the proved exact_pv subject: {error}') from error
    try:
        subject = ' '.join(ptxsource.strip_comments(text).split())
    except Exception as error:
        raise ValueError(f'cannot parse the PTX as the proved exact_pv subject: {error}') from error
    if hashlib.sha256(subject.encode('utf-8')).hexdigest() != expected:
        raise ValueError('PTX differs from the proved exact_pv subject (proofs/ExactPvPtxLaunch.v); '
                         'translation equivalence alone does not prove the PV algorithm')
