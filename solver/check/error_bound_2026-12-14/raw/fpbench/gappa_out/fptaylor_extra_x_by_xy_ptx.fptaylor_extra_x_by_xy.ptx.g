# @error_bound on `fptaylor_extra_x_by_xy` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r32(in_x);  # parameter `x`, an F32
x1 = r32(in_y);  # parameter `y`, an F32
n2 = r32(x0 + x1);
m2 = x0 + x1;
q3 = x0 / n2;
n3 = q3 + q3 * d3 + f3;
m3 = x0 / m2;
{ x0 in [1, 4] /\ x1 in [1, 4] /\ d3 in [-3b-23, 3b-23] /\ f3 in [-3b-149, 3b-149] ->
  |n3 - m3| <= 0.000000336778 }
n3 - m3 -> (q3 - m3) + q3 * d3 + f3 { n2 <> 0, m2 <> 0 };
$ x1 in 32, x0 in 32;
