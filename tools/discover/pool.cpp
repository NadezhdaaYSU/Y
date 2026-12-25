// pool.cpp (was sym2.cpp): symbolic search instance for u1+..+uk+g = B*u0 on [0, top(j)], 3 colours, k = M*j + I.
// Generalises sym.cpp (B = 1, M = 6, top = g(k^2+3k+3)) to any coefficient B, class modulus M and a top given in j.
// UNTRUSTED: everything it finds is re-checked by tools/param/check_cert.py. Identities are tested at J = 2^16 only.
// usage: pool M I g B k0 ad amax bd bmin bmax cmin cmax out.cnf out.meta parts...   (also writes out.cnf.rank)
//   env TOPJ="A,B,C": top(j) = A j^2 + B j + C (integers)
//   pool: (a/ad) k^2 + (bn/bd) k + floor(...) + d, a in 0..amax, bn/bd in [bmin,bmax], d in [cmin,cmax];
//         kept only when its j^2 and j coefficients are integers and 0 <= e(j) <= top(j) for all j >= j0
//   env FILTER=1: only a in {0, amax}; FILTER=2: also only k-coefficient numerators and constants that are 0 or a
//     multiple of 3 mod g, or at most 3 in size (a filter for large g)
//   parts: partitions "m1,m2,.." with mi = (p*k+o)/q + t written p:q:t[:o]; the last part is k - sum; skipped unless integral on the class
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <set>
#include <algorithm>
#include <cstdint>
#include <string>
using namespace std; typedef long long ll; static ll J = 1 << 16;
static ll fdiv(ll a, ll b) { ll q = a / b; if ((a % b) && ((a < 0) != (b < 0))) q--; return q; }
static bool nonneg(ll a, ll b, ll c, ll j0) {   // a j^2 + b j + c >= 0 for all integers j >= j0
  for (ll t = j0; t <= j0 + 400; t++) { ll A = a, B = 2 * a * t + b, C = a * t * t + b * t + c; if (C < 0) return false; if (A >= 0 && B + A >= 0) return true; }
  return false; }
struct Q { ll a, b, c; };
struct Out {   // buffered writer: the pool files run to hundreds of MB
  FILE* f; char b[1 << 20]; size_t p = 0;
  explicit Out(FILE* f) : f(f) {}
  void put(char c) { if (p == sizeof b) { fwrite(b, 1, p, f); p = 0; } b[p++] = c; }
  void str(const char* s) { while (*s) put(*s++); }
  void num(ll x) { char t[24]; int k = 0; bool neg = x < 0; unsigned long long u = neg ? 0ULL - (unsigned long long)x : x;
    do { t[k++] = '0' + u % 10; u /= 10; } while (u); if (neg) put('-'); while (k) put(t[--k]); }
  ~Out() { fwrite(b, 1, p, f); fclose(f); } };
// The distinct supports, each a sorted set of at most 4 element indices < 65535, packed 16 bits per index from the top
// (index + 1, so a shorter set never equals a longer one, and the keys sort as the sets do, shorter prefixes first), in an
// open-addressing table; `order` keeps them in the order found, which is the order of the t lines in the meta file.
// The CNF lists them in sorted order (support r: clauses n + 3r + 1 .. n + 3r + 3):
// the solver's refutation, and so the certificate found, depend on that order. out.cnf.rank gives, for each r, the
// support's place among the t lines (4-byte little-endian integers), which core.py uses.
struct Supports {
  vector<uint64_t> tab, order; size_t mask;
  Supports() : tab(1 << 20, 0), mask((1 << 20) - 1) {}
  static uint64_t mix(uint64_t x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ULL; x ^= x >> 29; return x; }
  bool insert(uint64_t key) {
    if (2 * (order.size() + 1) > tab.size()) {
      vector<uint64_t> old; old.swap(tab); tab.assign(2 * old.size(), 0); mask = tab.size() - 1;
      for (uint64_t k : old) if (k) { size_t h = mix(k) & mask; while (tab[h]) h = (h + 1) & mask; tab[h] = k; } }
    size_t h = mix(key) & mask;
    while (tab[h]) { if (tab[h] == key) return false; h = (h + 1) & mask; }
    tab[h] = key; order.push_back(key); return true; }
  size_t size() const { return order.size(); } };
int main(int argc, char** v) {
  if (argc < 15) { fprintf(stderr, "usage\n"); return 2; }
  if (getenv("NUMJ")) J = atoll(getenv("NUMJ"));   // numeric mode: evaluate at one concrete j (search aid only)
  ll M = atoll(v[1]), I = atoll(v[2]), g = atoll(v[3]), Bc = atoll(v[4]), k0 = atoll(v[5]), ad = atoll(v[6]), amax = atoll(v[7]);
  ll bd = atoll(v[8]), bmin = atoll(v[9]), bmax = atoll(v[10]), cmin = atoll(v[11]), cmax = atoll(v[12]);
  ll j0 = k0 > I ? (k0 - I + M - 1) / M : 0; ll K = M * J + I;
  ll Ua, Ub, Uc; if (!getenv("TOPJ") || sscanf(getenv("TOPJ"), "%lld,%lld,%lld", &Ua, &Ub, &Uc) != 3) { fprintf(stderr, "TOPJ\n"); return 2; }
  int fl = getenv("FILTER") ? atoi(getenv("FILTER")) : 0;
  auto okc = [&](ll x) { if (fl < 2) return true; ll y = ((x % g) + g) % g; return y == 0 || y % 3 == 0 || llabs(x) <= 3; };
  ll qlo = -1000000, qhi = 1000000; if (getenv("QB")) sscanf(getenv("QB"), "%lld,%lld", &qlo, &qhi);   // k-coefficient range when a > 0
  size_t maxsup = getenv("MAXSUP") ? atoll(getenv("MAXSUP")) : 12000000;
  vector<Q> P; set<tuple<ll, ll, ll>> seen;
  for (ll a = 0; a <= amax; a++) {
    if (fl && a != 0 && a != amax) continue;
    if ((a * M * M) % ad) continue;
    for (ll bn = bmin * bd; bn <= bmax * bd; bn++) {
      if (a > 0 && (bn < qlo * bd || bn > qhi * bd)) continue;
      if (!okc(bn)) continue;
      ll Bn = 2 * a * M * I * bd + M * bn * ad, Bd = ad * bd; if (Bn % Bd) continue;
      ll C0 = fdiv(a * I * I * bd + bn * I * ad, ad * bd);
      for (ll d = cmin; d <= cmax; d++) {
        if (!okc(d)) continue;
        Q q = {a * M * M / ad, Bn / Bd, C0 + d};
        if (!nonneg(q.a, q.b, q.c, j0) || !nonneg(Ua - q.a, Ub - q.b, Uc - q.c, j0)) continue;
        if (!seen.insert({q.a, q.b, q.c}).second) continue;
        P.push_back(q); } } }
  if (getenv("NUMJ")) {   // numeric mode: one variable per value
    vector<Q> R; set<ll> sv; for (auto& q : P) { ll v = q.a * J * J + q.b * J + q.c; if (sv.insert(v).second) R.push_back(q); } P = R; }
  size_t n = P.size(); if (n >= 65535) { fprintf(stderr, "pool too large (%zu elements)\n", n); return 2; }
  vector<ll> val(n); unordered_map<ll, int> ix; ix.reserve(4 * n);
  for (size_t x = 0; x < n; x++) { val[x] = P[x].a * J * J + P[x].b * J + P[x].c; ix[val[x]] = x; }
  ll top = Ua * J * J + Ub * J + Uc, Btop = Bc * top;
  vector<vector<ll>> parts, pm1, pm0;   // multiplicities: value at J, and as m1*j + m0
  for (int q = 15; q < argc; q++) {
    vector<ll> m, a1, a0; ll s = 0, s1 = 0, s0 = 0; bool ok = true; char buf[512]; strncpy(buf, v[q], 511); buf[511] = 0;
    for (char* t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
      ll p, dq, tt, o = 0; int got = sscanf(t, "%lld:%lld:%lld:%lld", &p, &dq, &tt, &o); if (got < 3) { ok = false; break; }
      if ((p * M) % dq || (p * I + o) % dq) { ok = false; break; }
      ll m1 = p * M / dq, m0 = (p * I + o) / dq + tt; m.push_back(m1 * J + m0); a1.push_back(m1); a0.push_back(m0); s += m.back(); s1 += m1; s0 += m0; }
    if (!ok || m.empty()) continue;
    m.push_back(K - s); a1.push_back(M - s1); a0.push_back(I - s0); parts.push_back(m); pm1.push_back(a1); pm0.push_back(a0); }
  Supports T; FILE* mfile = fopen(v[14], "w"); if (!mfile) { fprintf(stderr, "cannot write %s\n", v[14]); return 2; }
  bool over = false;
  {
  Out mf(mfile);
  { const ll head[9] = {M, I, g, Bc, j0, (ll)n, Ua, Ub, Uc}; mf.str("class");
    for (ll x : head) { mf.put(' '); mf.num(x); } mf.put('\n'); }
  for (size_t x = 0; x < n; x++) { mf.str("e "); mf.num(x); mf.put(' '); mf.num(P[x].a); mf.put(' '); mf.num(P[x].b); mf.put(' '); mf.num(P[x].c); mf.put('\n'); }
  auto emit = [&](const int* es, int ne, int z, size_t pi) {
    int t[4]; for (int q = 0; q < ne; q++) t[q] = es[q]; t[ne] = z; sort(t, t + ne + 1); int m = unique(t, t + ne + 1) - t;
    uint64_t key = 0; for (int q = 0; q < m; q++) key |= (uint64_t)(t[q] + 1) << (48 - 16 * q);
    if (!T.insert(key)) return;
    mf.put('t'); for (int q = 0; q < ne; q++) { mf.put(' '); mf.num(es[q]); } mf.put(' '); mf.num(z); mf.str(" |");
    for (int q = 0; q < ne; q++) { mf.put(' '); mf.num(pm1[pi][q]); mf.put(':'); mf.num(pm0[pi][q]); } mf.put('\n'); };
  for (size_t pi = 0; pi < parts.size(); pi++) {
    auto& m = parts[pi]; size_t before = T.size();
    if (m.size() == 2) {
      for (size_t x = 0; x < n; x++) { ll s = m[0] * val[x] + g; if (s > Btop) continue;
        for (size_t y = 0; y < n; y++) { ll w = s + m[1] * val[y]; if (w > Btop || w < 0 || w % Bc) continue;
          auto it = ix.find(w / Bc); if (it == ix.end()) continue; int es[2] = {(int)x, (int)y}; emit(es, 2, it->second, pi);
          if (T.size() > maxsup) break; }
        if (T.size() > maxsup) break; } }
    else if (m.size() == 3) {
      vector<int> X[3]; for (int q = 0; q < 3; q++) for (size_t x = 0; x < n; x++) if (m[q] == 0 || val[x] <= Btop / m[q] + J) X[q].push_back(x);
      for (int x : X[0]) for (int w : X[1]) { ll s = m[0] * val[x] + m[1] * val[w] + g; if (s > Btop + J * J) continue;
        for (int y : X[2]) { ll z = s + m[2] * val[y]; if (z % Bc) continue; auto it = ix.find(z / Bc); if (it == ix.end()) continue; int es[3] = {x, w, y}; emit(es, 3, it->second, pi); }
        if (T.size() > maxsup) break; } }
    if (T.size() > maxsup) { over = true; break; }
    fprintf(stderr, " part"); for (size_t q = 0; q < m.size(); q++) fprintf(stderr, " %lld:%lld", pm1[pi][q], pm0[pi][q]); fprintf(stderr, ": +%zu;", T.size() - before); }
  }
  if (over) { fprintf(stderr, "\ntoo many supports (more than %zu = MAXSUP)\n", maxsup); return 3; }
  fprintf(stderr, "\nclass %lld mod %lld g %lld B %lld pool %zu supports %zu\n", I, M, g, Bc, n, T.size());
  FILE* cf = fopen(v[13], "w"); if (!cf) { fprintf(stderr, "cannot write %s\n", v[13]); return 2; }
  int zero = ix.count(0) ? ix[0] : -1, gb = (g % Bc == 0 && ix.count(g / Bc)) ? ix[g / Bc] : -1;
  Out f(cf);
  f.str("p cnf "); f.num(3 * n); f.put(' '); f.num(n + 3 * T.size() + (zero >= 0) + (gb >= 0)); f.put('\n');
  for (size_t x = 0; x < n; x++) { f.num(3 * x + 1); f.put(' '); f.num(3 * x + 2); f.put(' '); f.num(3 * x + 3); f.str(" 0\n"); }
  vector<uint32_t> rank(T.size()); for (size_t i = 0; i < rank.size(); i++) rank[i] = i;
  sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) { return T.order[a] < T.order[b]; });
  for (uint32_t i : rank) { uint64_t key = T.order[i]; for (int q = 0; q < 3; q++) {
    for (int p = 48; p >= 0; p -= 16) { ll x = (key >> p) & 0xFFFF; if (!x) break; f.num(-(3 * (x - 1) + q + 1)); f.put(' '); } f.str("0\n"); } }
  { string rn = string(v[13]) + ".rank"; FILE* rf = fopen(rn.c_str(), "wb"); if (!rf) { fprintf(stderr, "cannot write %s\n", rn.c_str()); return 2; }
    unsigned char b4[4]; for (uint32_t i : rank) { for (int q = 0; q < 4; q++) b4[q] = (i >> (8 * q)) & 255; fwrite(b4, 1, 4, rf); } fclose(rf); }
  if (zero >= 0) { f.num(3 * zero + 1); f.str(" 0\n"); } if (gb >= 0) { f.num(3 * gb + 2); f.str(" 0\n"); }
  return 0; }
