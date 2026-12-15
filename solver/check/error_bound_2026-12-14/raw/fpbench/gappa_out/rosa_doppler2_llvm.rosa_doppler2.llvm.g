# @error_bound on `rosa_doppler2` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_u);  # parameter `u`, an F64
x1 = r64(in_v);  # parameter `v`, an F64
x2 = r64(in_T);  # parameter `T`, an F64
n3 = 2915025227559731b-43;
m3 = 331.4;
n4 = 5404319552844595b-53;
m4 = 0.6;
n5 = r64(n4 * x2);
m5 = m4 * x2;
n6 = r64(n3 + n5);
m6 = m3 + m5;
n7 = -n6;
m7 = -m6;
n8 = r64(n7 * x1);
m8 = m7 * x1;
n9 = r64(n6 + x0);
m9 = m6 + x0;
n11 = r64(n9 * n9);
m11 = m9 * m9;
n12 = r64(n8 / n11);
m12 = m8 / m11;
{ x0 in [-125, 125] /\ x1 in [15, 25000] /\ x2 in [-40, 60] ->
  |n12 - m12| <= 0.000000000000327812 }
$ x2 in 16, x1 in 16, x0 in 16;
