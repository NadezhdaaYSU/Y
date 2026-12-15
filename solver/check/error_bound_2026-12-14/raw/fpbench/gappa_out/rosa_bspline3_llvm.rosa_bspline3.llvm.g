# @error_bound on `rosa_bspline3` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_u);  # parameter `u`, an F64
n1 = r64(x0 * x0);
m1 = x0 * x0;
n2 = r64(n1 * x0);
m2 = m1 * x0;
n3 = -n2;
m3 = -m2;
n4 = 3b1;
n5 = r64(n3 / n4);
m5 = m3 / n4;
{ x0 in [0, 1] ->
  |n5 - m5| <= 0.0000000000000000557307 }
$ x0 in 256;
