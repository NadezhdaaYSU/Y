/-!
# A kernel-checkable LRAT checker (RUP steps), proved sound

A proof is checked in parts (`firstOk`, then `partOk`), each by
`decide +kernel`, which evaluates the checker in Lean's kernel: no compiled
code, no `native_decide`, no `Lean.ofReduceBool`. `first_sound`,
`part_sound` and `sat_empty` chain the parts into: no assignment satisfies
every clause of the formula.

The statement uses DIMACS literals (`Int`): `l` is true under `a : Nat → Bool`
when `a l.natAbs = decide (0 < l)`. Inside the checker a literal is a code
`x : Nat` (`2 * v` for `v`, `2 * v + 1` for `¬v`), and the literals assumed
true while a lemma is checked are the set bits of one `Nat`, so that a lookup
is a shift and a mask. The checker calls `Nat.land`, `Nat.lor`, `Nat.shiftLeft`,
`Nat.shiftRight`, `Nat.beq`, `Nat.mod`, `Nat.div` and `cond` directly: those are
what the kernel computes with GMP, while notation such as `|||` or `%` is first
unfolded through its instances. A literal 0 in the formula makes the check
fail. Only RUP lemmas (the empty clause last) and deletions are accepted.
-/

namespace YLrat

/-! ## Meaning -/

/-- The DIMACS literal `l` is true under `a`. -/
def LitTrue (a : Nat → Bool) (l : Int) : Prop := a l.natAbs = decide (0 < l)

/-- The literal with code `x` is true under `a`. -/
def LitC (a : Nat → Bool) (x : Nat) : Prop := a (x / 2) = decide (x % 2 = 0)

/-- Some literal of the clause (codes) is true under `a`. -/
def SatC (a : Nat → Bool) (c : List Nat) : Prop := ∃ x ∈ c, LitC a x

/-- The code of a DIMACS literal: `2 * v` for `v`, `2 * v + 1` for `-v`. -/
def code : Int → Nat
  | .ofNat n => Nat.mul 2 n
  | .negSucc n => Nat.succ (Nat.mul 2 (Nat.succ n))

/-- The code of the negated literal. -/
def negC (x : Nat) : Nat := cond (Nat.beq (Nat.mod x 2) 0) (Nat.succ x) (Nat.sub x 1)

theorem beq_iff {x y : Nat} : Nat.beq x y = true ↔ x = y :=
  ⟨Nat.eq_of_beq_eq_true, fun h => h ▸ Nat.beq_refl x⟩

theorem beq_false {x y : Nat} (h : Nat.beq x y = false) : x ≠ y := Nat.ne_of_beq_eq_false h

theorem litC_negC {a : Nat → Bool} (x : Nat) : LitC a (negC x) ↔ ¬ LitC a x := by
  unfold LitC negC
  cases hb : Nat.beq (Nat.mod x 2) 0
  · have h : ¬ (x % 2 = 0) := beq_false hb
    rw [Bool.cond_false, Nat.sub_eq]
    have h1 : (x - 1) / 2 = x / 2 := by omega
    have h2 : (x - 1) % 2 = 0 := by omega
    rw [h1, decide_eq_true h2, decide_eq_false h]
    cases a (x / 2) <;> simp
  · have h : x % 2 = 0 := beq_iff.mp hb
    rw [Bool.cond_true, Nat.succ_eq_add_one]
    have h1 : (x + 1) / 2 = x / 2 := by omega
    have h2 : ¬ ((x + 1) % 2 = 0) := by omega
    rw [h1, decide_eq_false h2, decide_eq_true h]
    cases a (x / 2) <;> simp

theorem litTrue_code {a : Nat → Bool} {l : Int} (h0 : l ≠ 0) :
    LitTrue a l → LitC a (code l) := by
  unfold LitTrue LitC
  intro h
  cases l with
  | ofNat n =>
    have hn : n ≠ 0 := by intro hz; subst hz; exact h0 rfl
    have hc : code (.ofNat n) = 2 * n := rfl
    rw [hc]
    have h1 : 2 * n / 2 = n := by omega
    have h2 : 2 * n % 2 = 0 := by omega
    have hpos : (0 : Int) < Int.ofNat n := by
      rw [Int.ofNat_eq_coe]; exact_mod_cast Nat.pos_of_ne_zero hn
    rw [h1, decide_eq_true h2]
    have e : (Int.ofNat n).natAbs = n := rfl
    rw [e, decide_eq_true hpos] at h
    exact h
  | negSucc n =>
    have hc : code (.negSucc n) = 2 * (n + 1) + 1 := rfl
    rw [hc]
    have h1 : (2 * (n + 1) + 1) / 2 = n + 1 := by omega
    have h2 : ¬ ((2 * (n + 1) + 1) % 2 = 0) := by omega
    have hneg : ¬ ((0 : Int) < Int.negSucc n) := Int.not_lt.mpr (Int.le_of_lt (Int.negSucc_lt_zero n))
    rw [h1, decide_eq_false h2]
    have e : (Int.negSucc n).natAbs = n + 1 := rfl
    rw [e, decide_eq_false hneg] at h
    exact h

/-! ## The set of literals assumed true: the set bits of a `Nat` -/

def put (m x : Nat) : Nat := Nat.lor m (Nat.shiftLeft 1 x)

/-- Bit `x` of `m`. -/
def tb (m x : Nat) : Bool := Nat.beq (Nat.land (Nat.shiftRight m x) 1) 1

theorem tb_eq (m x : Nat) : tb m x = m.testBit x := by
  unfold tb
  rw [Nat.testBit_eq_decide_div_mod_eq]
  have e : Nat.land (Nat.shiftRight m x) 1 = m / 2 ^ x % 2 := by
    show (m >>> x) &&& 1 = _
    rw [Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow]
  rw [e]
  cases hb : Nat.beq (m / 2 ^ x % 2) 1
  · exact (decide_eq_false (beq_false hb)).symm
  · exact (decide_eq_true (beq_iff.mp hb)).symm

theorem testBit_put (m x y : Nat) : tb (put m x) y = (tb m y || decide (x = y)) := by
  rw [tb_eq, tb_eq]
  unfold put
  show (m ||| (1 <<< x)).testBit y = _
  rw [Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow]

/-- The bits of the codes in a list. -/
def maskOf : List Nat → Nat
  | [] => 0
  | x :: xs => put (maskOf xs) x

theorem mem_of_testBit_maskOf : ∀ {xs : List Nat} {y : Nat}, tb (maskOf xs) y = true → y ∈ xs
  | [], y, h => by simp [maskOf, tb_eq, Nat.zero_testBit] at h
  | x :: xs, y, h => by
    rw [maskOf, testBit_put] at h
    rcases Bool.or_eq_true_iff.mp h with h | h
    · exact List.mem_cons_of_mem _ (mem_of_testBit_maskOf h)
    · rw [decide_eq_true_iff] at h
      exact h ▸ List.mem_cons_self

/-- Every literal whose bit is set is true under `a`. -/
def Inv (a : Nat → Bool) (m : Nat) : Prop := ∀ x, tb m x = true → LitC a x

/-! ## The clause database: a binary trie keyed by clause id -/

inductive Trie where
  | nil
  | node (v : Option (List Nat)) (z o : Trie)

namespace Trie

def v : Trie → Option (List Nat)
  | nil => none
  | node v _ _ => v

def z : Trie → Trie
  | nil => nil
  | node _ z _ => z

def o : Trie → Trie
  | nil => nil
  | node _ _ o => o

/-- The clause stored under key `k` (`fuel` bounds the key's bit length). -/
def find? : Nat → Nat → Trie → Option (List Nat)
  | _, _, nil => none
  | fuel, k, node v z o =>
    cond (Nat.beq k 0) v
      (match fuel with
       | 0 => none
       | f + 1 => cond (Nat.beq (Nat.mod k 2) 0) (find? f (Nat.div k 2) z) (find? f (Nat.div k 2) o))

/-- Stores `x` under key `k`; with too little fuel it stores nothing. -/
def set : Nat → Nat → Option (List Nat) → Trie → Trie
  | fuel, k, x, t =>
    cond (Nat.beq k 0) (node x t.z t.o)
      (match fuel with
       | 0 => t
       | f + 1 => cond (Nat.beq (Nat.mod k 2) 0) (node t.v (set f (Nat.div k 2) x t.z) t.o)
                    (node t.v t.z (set f (Nat.div k 2) x t.o)))

/-- Every clause stored satisfies `P`. -/
def All (P : List Nat → Prop) : Trie → Prop
  | nil => True
  | node v z o => (∀ c, v = some c → P c) ∧ All P z ∧ All P o

theorem all_v {P : List Nat → Prop} : ∀ {t : Trie}, All P t → ∀ c, t.v = some c → P c
  | nil, _, c, h => by simp [v] at h
  | node _ _ _, ⟨hv, _, _⟩, c, h => hv c h

theorem all_z {P : List Nat → Prop} : ∀ {t : Trie}, All P t → All P t.z
  | nil, _ => trivial
  | node _ _ _, ⟨_, hz, _⟩ => hz

theorem all_o {P : List Nat → Prop} : ∀ {t : Trie}, All P t → All P t.o
  | nil, _ => trivial
  | node _ _ _, ⟨_, _, ho⟩ => ho

theorem find?_all {P : List Nat → Prop} :
    ∀ {fuel k t c}, All P t → find? fuel k t = some c → P c
  | _, _, nil, _, _, h => by simp [find?] at h
  | fuel, k, node v z o, c, ⟨hv, hz, ho⟩, h => by
    unfold find? at h
    cases hk : Nat.beq k 0
    · rw [hk, Bool.cond_false] at h
      cases fuel with
      | zero => simp at h
      | succ f =>
        simp only at h
        cases hb : Nat.beq (Nat.mod k 2) 0
        · rw [hb, Bool.cond_false] at h
          exact find?_all ho h
        · rw [hb, Bool.cond_true] at h
          exact find?_all hz h
    · rw [hk, Bool.cond_true] at h
      exact hv c h

theorem set_all {P : List Nat → Prop} {x : Option (List Nat)} (hx : ∀ c, x = some c → P c) :
    ∀ {fuel k t}, All P t → All P (set fuel k x t)
  | fuel, k, t, ht => by
    unfold set
    cases hk : Nat.beq k 0
    · rw [Bool.cond_false]
      cases fuel with
      | zero => exact ht
      | succ f =>
        simp only
        cases hb : Nat.beq (Nat.mod k 2) 0
        · rw [Bool.cond_false]
          exact ⟨all_v ht, all_z ht, set_all hx (all_o ht)⟩
        · rw [Bool.cond_true]
          exact ⟨all_v ht, set_all hx (all_z ht), all_o ht⟩
    · rw [Bool.cond_true]
      exact ⟨hx, all_z ht, all_o ht⟩

end Trie

/-! ## Unit propagation over the hints -/

/-- The outcome of reading one hint clause. -/
inductive Res where
  | conflict
  | unit (u : Nat)
  | fail

/-- Reads clause `xs` with the literals of `m` true: `conflict` if every
literal is false, `unit u` if `u` is the only literal neither true nor false,
else `fail` (a true literal, or two free ones). `acc` is the free literal seen. -/
def scan (m : Nat) : List Nat → Option Nat → Res
  | [], none => .conflict
  | [], some u => .unit u
  | x :: xs, acc =>
    cond (tb m x) .fail
      (cond (tb m (negC x)) (scan m xs acc)
        (match acc with
         | none => scan m xs (some x)
         | some _ => .fail))

theorem scan_conflict {a : Nat → Bool} {m : Nat} (hm : Inv a m) :
    ∀ {xs : List Nat} {acc : Option Nat}, scan m xs acc = .conflict →
      acc = none ∧ ∀ x ∈ xs, ¬ LitC a x
  | [], none, _ => ⟨rfl, by simp⟩
  | [], some _, h => by simp [scan] at h
  | x :: xs, acc, h => by
    unfold scan at h
    cases h1 : tb m x
    · rw [h1, Bool.cond_false] at h
      cases hneg : tb m (negC x)
      · rw [hneg, Bool.cond_false] at h
        cases acc with
        | none => exact absurd (scan_conflict hm h).1 (by simp)
        | some _ => cases h
      · rw [hneg, Bool.cond_true] at h
        obtain ⟨hacc, hxs⟩ := scan_conflict hm h
        refine ⟨hacc, ?_⟩
        intro y hy
        rcases List.mem_cons.mp hy with rfl | hy
        · exact (litC_negC y).mp (hm _ hneg)
        · exact hxs y hy
    · rw [h1, Bool.cond_true] at h
      cases h

theorem scan_acc_unit {m : Nat} : ∀ {xs : List Nat} {v u : Nat},
    scan m xs (some v) = .unit u → u = v
  | [], v, u, h => by simp [scan] at h; exact h.symm
  | x :: xs, v, u, h => by
    unfold scan at h
    cases h1 : tb m x
    · rw [h1, Bool.cond_false] at h
      cases hneg : tb m (negC x)
      · rw [hneg, Bool.cond_false] at h
        cases h
      · rw [hneg, Bool.cond_true] at h
        exact scan_acc_unit h
    · rw [h1, Bool.cond_true] at h
      cases h

theorem scan_unit {a : Nat → Bool} {m : Nat} (hm : Inv a m) :
    ∀ {xs : List Nat} {acc : Option Nat} {u : Nat}, scan m xs acc = .unit u →
      (∀ x ∈ xs, x ≠ u → ¬ LitC a x) ∧ (u ∈ xs ∨ acc = some u)
  | [], none, _, h => by simp [scan] at h
  | [], some w, u, h => by
    simp [scan] at h
    subst h
    exact ⟨by simp, Or.inr rfl⟩
  | x :: xs, acc, u, h => by
    unfold scan at h
    cases h1 : tb m x
    · rw [h1, Bool.cond_false] at h
      cases hneg : tb m (negC x)
      · rw [hneg, Bool.cond_false] at h
        cases acc with
        | none =>
          have hux : u = x := scan_acc_unit h
          obtain ⟨hxs, _⟩ := scan_unit hm h
          refine ⟨?_, Or.inl (hux ▸ List.mem_cons_self)⟩
          intro y hy hyu
          rcases List.mem_cons.mp hy with rfl | hy
          · exact absurd hux.symm hyu
          · exact hxs y hy hyu
        | some _ => cases h
      · rw [hneg, Bool.cond_true] at h
        obtain ⟨hxs, hu⟩ := scan_unit hm h
        refine ⟨?_, ?_⟩
        · intro y hy hyu
          rcases List.mem_cons.mp hy with rfl | hy
          · exact (litC_negC y).mp (hm _ hneg)
          · exact hxs y hy hyu
        · rcases hu with hu | hu
          · exact Or.inl (List.mem_cons_of_mem _ hu)
          · exact Or.inr hu
    · rw [h1, Bool.cond_true] at h
      cases h

/-- Propagates over the hints in order; `true` when one is in conflict. -/
def prop (db : Trie) : Nat → List Nat → Bool
  | _, [] => false
  | m, h :: hs =>
    match db.find? 64 h with
    | none => false
    | some d =>
      match scan m d none with
      | .conflict => true
      | .unit u => prop db (put m u) hs
      | .fail => false

theorem prop_sound {a : Nat → Bool} {db : Trie} (hdb : db.All (SatC a)) :
    ∀ {m : Nat} {hs : List Nat}, Inv a m → prop db m hs = true → False
  | _, [], _, h => by simp [prop] at h
  | m, h :: hs, hm, hp => by
    unfold prop at hp
    split at hp
    · cases hp
    · rename_i d hd
      obtain ⟨y, hy, hyt⟩ : SatC a d := Trie.find?_all hdb hd
      split at hp
      · rename_i hc
        exact (scan_conflict hm hc).2 y hy hyt
      · rename_i u hc
        obtain ⟨hxs, _⟩ := scan_unit hm hc
        have hut : LitC a u := by
          by_cases hyu : y = u
          · exact hyu ▸ hyt
          · exact absurd hyt (hxs y hy hyu)
        refine prop_sound hdb (m := put m u) ?_ hp
        intro x hx
        rw [testBit_put] at hx
        rcases Bool.or_eq_true_iff.mp hx with hx | hx
        · exact hm x hx
        · rw [decide_eq_true_iff] at hx
          exact hx ▸ hut
      · cases hp

/-- The clause `c` (codes) follows from the database by unit propagation. -/
def rup (db : Trie) (c : List Nat) (hints : List Nat) : Bool :=
  prop db (maskOf (c.map negC)) hints

theorem rup_sound {a : Nat → Bool} {db : Trie} (hdb : db.All (SatC a)) {c : List Nat}
    {hints : List Nat} (h : rup db c hints = true) : SatC a c := by
  apply Classical.byContradiction
  intro hns
  apply prop_sound hdb _ h
  intro y hy
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp (mem_of_testBit_maskOf hy)
  exact (litC_negC x).mpr (fun ht => hns ⟨x, hx, ht⟩)

/-! ## The proof -/

/-- One proof step: a RUP lemma (codes; the empty clause ends the proof) or
deletions. -/
inductive Step where
  | add (id : Nat) (c : List Nat) (hints : List Nat)
  | del (ids : List Nat)

def delAll (db : Trie) : List Nat → Trie
  | [] => db
  | i :: is => delAll (db.set 64 i none) is

theorem delAll_all {P : List Nat → Prop} : ∀ {db : Trie} {ids : List Nat},
    db.All P → (delAll db ids).All P
  | _, [], h => h
  | db, i :: is, h =>
    delAll_all (db := db.set 64 i none) (ids := is) (Trie.set_all (fun c hc => by cases hc) h)

/-- Bool equality of two lists of codes. -/
def eqL : List Nat → List Nat → Bool
  | [], [] => true
  | x :: xs, y :: ys => Nat.beq x y && eqL xs ys
  | _, _ => false

theorem eqL_eq : ∀ {xs ys : List Nat}, eqL xs ys = true → xs = ys
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [eqL] at h
  | _ :: _, [], h => by simp [eqL] at h
  | x :: xs, y :: ys, h => by
    simp only [eqL, Bool.and_eq_true] at h
    rw [beq_iff.mp h.1, eqL_eq h.2]

/-- Every clause of `out` is in the database under its id, as written. -/
def allIn (db : Trie) : List (Nat × List Nat) → Bool
  | [] => true
  | p :: ps =>
    (match db.find? 64 p.1 with
     | some d => eqL d p.2
     | none => false) && allIn db ps

theorem allIn_sound {a : Nat → Bool} {db : Trie} (hdb : db.All (SatC a)) :
    ∀ {out : List (Nat × List Nat)}, allIn db out = true → ∀ p ∈ out, SatC a p.2
  | [], _, p, hp => by cases hp
  | q :: qs, h, p, hp => by
    simp only [allIn, Bool.and_eq_true] at h
    rcases List.mem_cons.mp hp with rfl | hp
    · obtain ⟨h1, _⟩ := h
      split at h1
      · rename_i d hd
        rw [← eqL_eq h1]
        exact Trie.find?_all hdb hd
      · cases h1
    · exact allIn_sound hdb h.2 p hp

/-- Runs the steps of a part; at its end every clause of `out` must be in the
database as written. `true` at once when the empty clause is proved. -/
def runP (out : List (Nat × List Nat)) : Trie → List Step → Bool
  | db, [] => allIn db out
  | db, .add id c hints :: rest =>
    rup db c hints && (c.isEmpty || runP out (db.set 64 id (some c)) rest)
  | db, .del ids :: rest => runP out (delAll db ids) rest

theorem runP_sound {a : Nat → Bool} {out : List (Nat × List Nat)} : ∀ {db : Trie} {steps : List Step},
    db.All (SatC a) → runP out db steps = true → ∀ p ∈ out, SatC a p.2
  | _, [], hdb, h => allIn_sound hdb h
  | db, .add id c hints :: rest, hdb, h => by
    simp only [runP, Bool.and_eq_true, Bool.or_eq_true] at h
    obtain ⟨hr, h⟩ := h
    have hc : SatC a c := rup_sound hdb hr
    rcases h with he | h
    · obtain ⟨x, hx, _⟩ := hc
      cases c with
      | nil => simp at hx
      | cons _ _ => simp at he
    · exact runP_sound (Trie.set_all (fun x hx => by cases hx; exact hc) hdb) h
  | db, .del ids :: rest, hdb, h => by
    simp only [runP] at h
    exact runP_sound (delAll_all hdb) h

/-- The database holding the clauses of `ps` under their ids. -/
def build : List (Nat × List Nat) → Trie → Trie
  | [], t => t
  | p :: ps, t => build ps (t.set 64 p.1 (some p.2))

theorem build_all {a : Nat → Bool} : ∀ {ps : List (Nat × List Nat)} {t : Trie},
    (∀ p ∈ ps, SatC a p.2) → t.All (SatC a) → (build ps t).All (SatC a)
  | [], _, _, ht => ht
  | p :: ps, t, hp, ht => by
    have hc : ∀ c, some p.2 = some c → SatC a c := by
      intro c hc
      injection hc with hc
      exact hc ▸ hp p List.mem_cons_self
    exact build_all (ps := ps) (t := t.set 64 p.1 (some p.2))
      (fun q hq => hp q (List.mem_cons_of_mem _ hq)) (Trie.set_all hc ht)

/-! ## Checking in parts

A long proof is checked in parts, each its own theorem, so that the kernel's
memory (it keeps every term it computes until the theorem is checked) stays
bounded by one part. A part starts from the clauses `inp` that it and the
parts after it use, written out with their ids, and must end with the
clauses `out` that the parts after it use. The last part's `out` is the
empty clause alone. -/

/-- The part `steps` takes the clauses `inp` to the clauses `out`. -/
def partOk (inp : List (Nat × List Nat)) (steps : List Step) (out : List (Nat × List Nat)) : Bool :=
  runP out (build inp .nil) steps

theorem part_sound {a : Nat → Bool} {inp out : List (Nat × List Nat)} {steps : List Step}
    (h : partOk inp steps out = true) (hin : ∀ p ∈ inp, SatC a p.2) : ∀ p ∈ out, SatC a p.2 :=
  runP_sound (build_all (t := .nil) hin trivial) h

/-- The empty clause is never satisfied. -/
theorem sat_empty {a : Nat → Bool} {i : Nat} (h : ∀ p ∈ [(i, ([] : List Nat))], SatC a p.2) : False := by
  obtain ⟨_, hx, _⟩ := h _ List.mem_cons_self
  cases hx

/-! ## The formula -/

/-- The database holding `cnf`'s clauses (as codes) under ids `i`, `i + 1`,
...; `none` if a clause holds the literal 0. -/
def init : Nat → List (List Int) → Trie → Option Trie
  | _, [], t => some t
  | i, c :: cs, t =>
    cond (c.any (fun l => Nat.beq l.natAbs 0)) none
      (init (Nat.succ i) cs (t.set 64 i (some (c.map code))))

theorem init_all {a : Nat → Bool} : ∀ {i : Nat} {cnf : List (List Int)} {t t' : Trie},
    (∀ c ∈ cnf, ∃ l ∈ c, LitTrue a l) → t.All (SatC a) → init i cnf t = some t' →
    t'.All (SatC a)
  | _, [], _, _, _, ht, h => by simp [init] at h; exact h ▸ ht
  | i, c :: cs, t, t', hc, ht, h => by
    unfold init at h
    cases h0b : c.any (fun l => Nat.beq l.natAbs 0)
    · rw [h0b, Bool.cond_false] at h
      have h0 : ¬ (c.any (fun l => Nat.beq l.natAbs 0) = true) := by rw [h0b]; decide
      refine init_all (i := Nat.succ i) (cnf := cs) (t := t.set 64 i (some (c.map code)))
        (fun x hx => hc x (List.mem_cons_of_mem _ hx)) (Trie.set_all ?_ ht) h
      intro x hx
      injection hx with hx
      subst hx
      obtain ⟨l, hl, hlt⟩ := hc c List.mem_cons_self
      have hl0 : l ≠ 0 := by
        intro hz
        subst hz
        exact h0 (List.any_eq_true.mpr ⟨0, hl, rfl⟩)
      exact ⟨code l, List.mem_map_of_mem hl, litTrue_code hl0 hlt⟩
    · rw [h0b, Bool.cond_true] at h
      cases h

/-- The first part: it starts from the formula's clauses, with ids 1, 2, ...
in order. -/
def firstOk (cnf : List (List Int)) (steps : List Step) (out : List (Nat × List Nat)) : Bool :=
  match init 1 cnf .nil with
  | some db => runP out db steps
  | none => false

theorem first_sound {a : Nat → Bool} {cnf : List (List Int)} {steps : List Step}
    {out : List (Nat × List Nat)} (h : firstOk cnf steps out = true)
    (hcnf : ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l)) : ∀ p ∈ out, SatC a p.2 := by
  unfold firstOk at h
  split at h
  · rename_i db hdb
    exact runP_sound (init_all (i := 1) (t := Trie.nil) hcnf trivial hdb) h
  · cases h

/-! ## Reading the clauses passed between parts

The clauses passed from one part to the next are written as a list of
numbers, each holding up to a few hundred 32-bit fields, read by the kernel
with `Nat.land` and `Nat.shiftRight` (run with GMP): Lean reads a long list
of pairs written out slowly. Reading needs no proof: whatever it gives is
what the parts are checked against. (The formula and the steps are written
out: the kernel checks a proof whose numbers it must first read from such
numbers 1.5 to 2.5 times slower.)

Each number starts with the count of clauses in it, in the low 32 bits; a
clause is `id, n, x1, ..., xn` with codes `xi`. -/

def lo32 (n : Nat) : Nat := Nat.land n 4294967295

def hi32 (n : Nat) : Nat := Nat.shiftRight n 32

/-- `n` without its low `k` fields. -/
def drop32 (k n : Nat) : Nat := Nat.shiftRight n (Nat.mul 32 k)

/-- `k` fields. -/
noncomputable def rdList (k : Nat) : Nat → List Nat :=
  @Nat.rec (fun _ => Nat → List Nat) (fun _ => []) (fun _ ih n => lo32 n :: ih (hi32 n)) k

/-- `k` clauses with their ids, then `tl`. -/
noncomputable def rdLive (k : Nat) : Nat → List (Nat × List Nat) → List (Nat × List Nat) :=
  @Nat.rec (fun _ => Nat → List (Nat × List Nat) → List (Nat × List Nat)) (fun _ tl => tl)
    (fun _ ih n tl =>
      (lo32 n, rdList (lo32 (hi32 n)) (drop32 2 n)) :: ih (drop32 (Nat.add 2 (lo32 (hi32 n))) n) tl) k

/-- Clauses with ids in numbers. -/
noncomputable def liveOf (ns : List Nat) : List (Nat × List Nat) :=
  @List.rec Nat (fun _ => List (Nat × List Nat)) [] (fun n _ ih => rdLive (lo32 n) (hi32 n) ih) ns

end YLrat
