# @error_bound on `rosa_verhulst` (line 2), the LLVM backend (native, --emit-llvm, --jit).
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
n4 = 1b0;
n5 = r64(x0 / n2);
m5 = x0 / m2;
n6 = r64(n4 + n5);
m6 = n4 + m5;
n7 = r64(n3 / n6);
m7 = m3 / m6;
{ x0 in [0.1, 0.3] ->
  |n7 - m7| <= 0.000000000000000355452 }
$ x0 in 256;
