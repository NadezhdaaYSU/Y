#include <boost/numeric/interval.hpp>
#include <cstdio>
#include <cstring>
#include <cstdint>
using namespace boost::numeric; using namespace interval_lib;
typedef interval<double, policies<save_state<rounded_transc_opp<double> >, checking_base<double> > > P;
typedef unprotect<P>::type F;
static uint64_t b(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
int main(int argc, char **argv) {
  volatile double one = 1.0, three = 3.0;
  P::traits_type::rounding rnd;
  double o = one, t = three;
  F x(o, o), y(t, t);
  F r = x / y;
  printf("%016llx %016llx\n", (unsigned long long)b(r.lower()), (unsigned long long)b(r.upper()));
  return 0;
}
