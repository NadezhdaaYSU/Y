# @error_bound on `rosa_predatorprey` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = 1b2;
n2 = 4998995586381251b-52;
m2 = 1.11;
n3 = r64(n1 * x0);
m3 = n1 * x0;
n4 = r64(n3 * x0);
m4 = m3 * x0;
n5 = 1b0;
n6 = r64(x0 / n2);
m6 = x0 / m2;
n8 = r64(n6 * n6);
m8 = m6 * m6;
n9 = r64(n5 + n8);
m9 = n5 + m8;
n10 = r64(n4 / n9);
m10 = m4 / m9;
{ x0 in [0.1, 0.3] ->
  |n10 - m10| <= 0.000000000000000161076 }
$ x0 in 256;
