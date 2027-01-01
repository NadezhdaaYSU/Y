(* One valuation satisfies the whole balanced formula. *)
Require Import List Bool PArith NArith Arith Lia Permutation FMapPositive.
Require Import Rup Cnf Case Words Host Small Tmpl Tmpl2 Tmpl3 Reps Cover Cover2 Apply Local Ticket Deg Pair2 Chart Bal BalSat BalEmb BalEmb2 BalGuard.
Import ListNotations.
Local Open Scope N_scope.

(* ---- auxiliary variables lie above the edge variables ---- *)
Lemma table_top : forallb (fun kv => (fst kv <=? 7080)%positive) (PM.elements Cnf.table) = true.
Proof. vm_compute. reflexivity. Qed.
Lemma table_aux i : PM.find (avar i) Cnf.table = None.
Proof.
  destruct (PM.find (avar i) Cnf.table) as [t|] eqn:E; [|reflexivity]. exfalso. apply PM.elements_correct in E. pose proof table_top as Q. rewrite forallb_forall in Q.
  specialize (Q _ E). cbn [fst] in Q. apply Pos.leb_le in Q. unfold avar in Q. pose proof (N.succ_pos_spec (7080 + i)). lia.
Qed.
Section Val.
Variable w : N -> N -> N.
Variable fg : N -> N.
Variable fb' : N -> N * (N -> N).
Definition aux (x : positive) : bool :=
  let i := N.pos x - 7081 in
  if i <? 3720 then fg (i / 120) =? i mod 120 else
  let j := i - 3720 in let b := j / 300 in let k := j mod 300 in
  if k <? 286 then snd (fb' b) (k / 11) =? k mod 11 else fst (fb' b) =? k - 286.
Definition vl : val := fun x => match PM.find x Cnf.table with Some (u,v,c) => w u v =? c | None => aux x end.
Lemma vl_var m u v c : m <= 60 -> u < v -> v < m -> c < 4 -> vl (var u v c) = (w u v =? c).
Proof. intros. unfold vl. rewrite table_find by lia. reflexivity. Qed.
Lemma vl_avar i : vl (avar i) = if i <? 3720 then fg (i / 120) =? i mod 120 else
  let j := i - 3720 in let b := j / 300 in let k := j mod 300 in if k <? 286 then snd (fb' b) (k / 11) =? k mod 11 else fst (fb' b) =? k - 286.
Proof.
  unfold vl. rewrite table_aux. unfold aux, avar. rewrite N.succ_pos_spec. replace (N.succ (7080 + i) - 7081) with i by lia. reflexivity.
Qed.
Lemma dm a q x : x < a -> (a * q + x) / a = q /\ (a * q + x) mod a = x.
Proof. intros. split; [symmetry; apply (N.div_unique _ _ _ x); lia|symmetry; apply (N.mod_unique _ _ q); lia]. Qed.
Lemma vl_sel g j : g < 31 -> j < 120 -> vl (selv g j) = (fg g =? j).
Proof. intros. unfold selv. rewrite vl_avar. destruct (N.ltb_spec (120 * g + j) 3720); [|lia]. destruct (dm 120 g j ltac:(lia)) as [-> ->]. reflexivity. Qed.
Lemma vl_tab b k : k < 6 -> vl (tabv b k) = (fst (fb' b) =? k).
Proof.
  intros. unfold tabv. rewrite vl_avar. destruct (N.ltb_spec (3720 + (300 * b + (286 + k))) 3720); [lia|]. cbv zeta.
  replace (3720 + (300 * b + (286 + k)) - 3720) with (300 * b + (286 + k)) by lia. destruct (dm 300 b (286 + k) ltac:(lia)) as [-> ->].
  destruct (N.ltb_spec (286 + k) 286); [lia|]. now replace (286 + k - 286) with k by lia.
Qed.
Lemma vl_role b i j : i < 26 -> j < 11 -> vl (role b i j) = (snd (fb' b) i =? j).
Proof.
  intros. unfold role. rewrite vl_avar. destruct (N.ltb_spec (3720 + (300 * b + (11 * i + j))) 3720); [lia|]. cbv zeta.
  replace (3720 + (300 * b + (11 * i + j)) - 3720) with (300 * b + (11 * i + j)) by lia. destruct (dm 300 b (11 * i + j) ltac:(lia)) as [-> ->].
  destruct (N.ltb_spec (11 * i + j) 286); [|lia]. destruct (dm 11 i j ltac:(lia)) as [-> ->]. reflexivity.
Qed.
End Val.

(* ---- the map of known colours is truthful ---- *)
Lemma var_inj u v u' v' : u < v -> v < 60 -> u' < v' -> v' < 60 -> var u v 0 = var u' v' 0 -> u = u' /\ v = v'.
Proof.
  intros A B C D E. pose proof (table_find u v 0 A B ltac:(lia)) as X. rewrite E, (table_find u' v' 0 C D ltac:(lia)) in X. now injection X as -> ->.
Qed.
Section Known.
Variable col : coloring.
Hypothesis H : host col.
Variable vs : list nat.
Hypothesis V : vlist vs.
Notation w := (wcol col vs).
Notation m := (len vs).
Definition truthful (M : PM.t N) : Prop := forall u v c, u < m -> v < m -> u <> v -> PM.find (ekey u v) M = Some c -> w u v = c.
Lemma ekey_eq u v u' v' : u < m -> v < m -> u <> v -> u' < m -> v' < m -> u' <> v' -> ekey u v = ekey u' v' -> w u v = w u' v'.
Proof.
  pose proof (vlist_length _ V) as L. intros. unfold ekey in *.
  destruct (N.ltb_spec u v), (N.ltb_spec u' v'); apply var_inj in H6 as [-> ->]; try lia; try reflexivity; unfold wcol; apply (h_sym _ H).
Qed.
Lemma kmap_true fs : Forall (fact_in col vs) fs -> truthful (kmap fs).
Proof.
  unfold kmap. assert (G : forall M, truthful M -> Forall (fact_in col vs) fs -> truthful (fold_left (fun m f => if fb f then PM.add (ekey (fu f) (fv f)) (fc f) m else m) fs M)).
  { induction fs as [|f fs IH]; intros M T F; [exact T|]. inversion F as [|? ? F1 F2]; subst. cbn [fold_left]. apply IH; [|exact F2].
    destruct F1 as (A & B & D & C & E). destruct (fb f); [|exact T]. intros u v c Hu Hv N Q. destruct (Pos.eq_dec (ekey u v) (ekey (fu f) (fv f))) as [X|X].
    - rewrite X, PM.gss in Q. injection Q as <-. apply N.eqb_eq in E. rewrite <- E. now apply ekey_eq.
    - rewrite PM.gso in Q by exact X. now apply T. }
  intros F. apply G; [|exact F]. intros u v c _ _ _ Q. rewrite PM.gempty in Q. discriminate.
Qed.
Lemma known_true M u v c : truthful M -> u < m -> v < m -> known M u v = Some c -> w u v = c.
Proof. intros T Hu Hv E. unfold known in E. destruct (N.eqb_spec u v); [discriminate|]. now apply T. Qed.
End Known.

(* ---- the formula ---- *)
Definition gdesc := (N * N * list N * list N)%type.
Definition glist (c : bcase) : list gdesc :=
  map (fun u => (u, 3, Ys c, fam (bt2 c) (bn c))) (map (N.add (xo c)) (range 15)) ++ map (fun u => (u, 2, Xs c, fam (bt3 c) 16)) (Ys c).
Definition guard_true (w : N -> N -> N) (G : gdesc) (i : N) : Prop :=
  let '(u,k,W,FM) := G in i < len FM /\ forall x, x < len W -> N.testbit (nthN FM i) x = (w u (nthN W x) =? k).
Definition guard_wf (n : N) (G : gdesc) : Prop :=
  let '(u,k,W,FM) := G in len FM <= 120 /\ k < 4 /\ u < n /\ forall v, In v W -> v < n /\ v <> u.

Section Main.
Variable c : bcase.
Variable col : coloring.
Hypothesis H : host col.
Variable vs : list nat.
Hypothesis V : vlist vs.
Hypothesis L : len vs = bm c.
Hypothesis F : Forall (fact_in col vs) (bfacts c).
Hypothesis D2 : forall v, (v < 60)%nat -> 15 <= deg col v 2.
Hypothesis D3 : forall v, (v < 60)%nat -> 15 <= deg col v 3.
Hypothesis GW : forall G, In G (glist c) -> guard_wf (bm c) G.
Hypothesis GL : len (glist c) <= 31.
Hypothesis GT : forall G, In G (glist c) -> exists i, guard_true (wcol col vs) G i.
Notation w := (wcol col vs).
Notation M := (kmap (bfacts c)).
Lemma m60 : bm c <= 60. Proof. pose proof (vlist_length _ V). lia. Qed.
Definition Wof (K : N * N * list N * list N) : list N :=
  let '(u,o,own,cand) := K in filter (fun x => negb (x =? u) && match known M u x with Some k => k =? o | None => true end) cand.
Definition block_true (b : N) (y : N * (N -> N)) : Prop :=
  match nth_error (centres c) (N.to_nat b) with
  | Some (u,o,own,cand) => forall A, block_ok M (bm c) u o A (Wof (u,o,own,cand)) = true -> find (pent M o) (perms (filter (fun x => kis M u x o) own)) = Some A ->
      witness col vs u o A (Wof (u,o,own,cand)) (fst y) (snd y)
  | None => True end.
Lemma Km u v k : u < bm c -> v < bm c -> known M u v = Some k -> w u v = k.
Proof. intros Hu Hv E. rewrite <- L in *. apply (known_true col vs M); auto. now apply kmap_true. Qed.
Lemma centre_col K : In K (centres c) -> let '(u,o,_,_) := K in o = 2 \/ o = 3.
Proof.
  unfold centres. cbv zeta. rewrite !in_app_iff, !in_map_iff. intros [(u & <- & _)|[(u & <- & _)|(u & <- & _)]]; auto.
Qed.
Lemma u_deg u o A W : o = 2 \/ o = 3 -> block_ok M (bm c) u o A W = true -> 15 <= deg col (at_ vs u) o.
Proof.
  intros E Ok. assert (Hu : (at_ vs u < 60)%nat).
  { apply at_lt; [exact V|]. rewrite L. unfold block_ok in Ok. apply andb_true_iff in Ok as [_ Ok]. rewrite forallb_forall in Ok. apply N.ltb_lt, Ok. now left. }
  destruct E as [->| ->]; auto.
Qed.
Lemma blocks_ex b : exists y, block_true b y.
Proof.
  unfold block_true. destruct (nth_error (centres c) (N.to_nat b)) as [[[[u o] own] cand]|] eqn:E; [|exists (0, fun _ => 0); exact I].
  apply nth_error_In in E. apply centre_col in E. cbv beta iota in E.
  destruct (find (pent M o) (perms (filter (fun x => kis M u x o) own))) as [A|] eqn:Fd; [|exists (0, fun _ => 0); intros; discriminate].
  destruct (block_ok M (bm c) u o A (Wof (u,o,own,cand))) eqn:Ok; [|exists (0, fun _ => 0); intros A' X Y; injection Y as <-; congruence].
  destruct (witness_ex col H vs V (bm c) L M Km u o A _ Ok E (u_deg u o A _ E Ok)) as (k0 & rho & W).
  exists (k0,rho). intros A' _ Y. injection Y as <-. exact W.
Qed.
Theorem bformula_sat : exists s, sat s (bformula c).
Proof.
  pose proof m60 as M60.
  destruct (choice (0, fun _ : N => 0) block_true (len (centres c)) (fun b _ => blocks_ex b)) as (fb' & FB).
  assert (GE : forall g, g < len (glist c) -> exists i, guard_true w (nth (N.to_nat g) (glist c) (0,0,[],[])) i) by (intros g Hg; apply GT, nth_In; lia).
  destruct (choice 0 _ _ GE) as (fg & FG).
  set (s := vl w fg fb'). exists s.
  assert (Sv : forall u v k, u < v -> v < bm c -> k < 4 -> s (var u v k) = (w u v =? k)) by (intros; now apply (vl_var w fg fb' (bm c))).
  assert (Ws : forall u v, w u v = w v u) by (intros; apply (h_sym _ H)). assert (Wc : forall u v, w u v < 4) by (intros; apply (h_rng _ H)).
  assert (Wg : forall u v x, u < v -> v < x -> x < bm c -> ~ (w u v = w u x /\ w u x = w v x)).
  { intros u v x A B C. assert (Hu : u < bm c) by lia. assert (Hv : v < bm c) by lia. rewrite <- L in Hu, Hv, C.
    unfold wcol. apply (h_good _ H); try (now apply at_lt); intros X; apply at_inj in X; auto; try apply V; lia. }
  intros cl I. unfold bformula, formula in I. cbv zeta in I. apply in_app_or in I as [I|I]; [|apply in_app_or in I as [I|I]].
  - apply in_map_iff in I as (f & <- & If). pose proof (proj1 (Forall_forall _ _) F f If) as (A & B & Dn & C & E). rewrite L in A, B.
    unfold csat, unit_of. cbn [existsb]. rewrite orb_false_r. destruct (fb f).
    + rewrite (pos_val w (bm c) s Ws Sv) by assumption. exact E. + rewrite (neg_val w (bm c) s Ws Sv) by assumption. now rewrite E.
  - apply in_app_or in I as [I|I]; [now apply (amo_edges_ok w (bm c) s Sv)|]. apply in_app_or in I as [I|I].
    + change (bguards c) with (flat_map (fun '(g,(u,k,W,FM)) => guard_clauses g u k W FM) (numbered (glist c))) in I. apply in_flat_map in I as ([g G] & Ig & I). apply numbered_in in Ig as [Ig Eg].
      specialize (FG g Ig). rewrite (nth_error_nth _ _ _ Eg) in FG. apply nth_error_In in Eg. specialize (GW G Eg). destruct G as [[[u k] W] FM].
      destruct FG as [G1 G2]. destruct GW as (G3 & G4 & G5 & G6).
      apply (guard_clauses_ok w (bm c) s Ws Sv g u k W FM (fg g)); auto. intros j Hj. apply vl_sel; [exact (N.lt_le_trans _ _ _ Ig GL)|exact Hj].
    + apply in_flat_map in I as ([b K] & Ib & I). apply numbered_in in Ib as [Ib Eb]. specialize (FB b Ib). unfold block_true in FB. rewrite Eb in FB.
      apply nth_error_In, centre_col in Eb. destruct K as [[[u o] own] cand]. unfold emb_block in I.
      destruct (find (pent M o) (perms (filter (fun x => kis M u x o) own))) as [A|] eqn:Fd; [|destruct I]. cbv zeta in I.
      change (filter _ cand) with (Wof (u,o,own,cand)) in I.
      destruct (block_ok M (bm c) u o A (Wof (u,o,own,cand))) eqn:Ok; [|destruct I]. specialize (FB A Ok eq_refl).
      destruct (ok_parts col vs (bm c) L M Km u o A _ Ok Eb (u_deg u o A _ Eb Ok)) as (O1 & O2 & _ & _ & O5 & O6).
      apply (emb_clauses_ok col H vs (bm c) M Km b u o A _ O1 O2 O5 O6 ltac:(lia) (fst (fb' b)) (snd (fb' b)) FB s Sv); auto.
      * intros k Hk. now apply vl_tab. * intros i j Hi Hj. now apply vl_role.
  - now apply (base_ok w (bm c) s Wc Wg Sv).
Qed.
End Main.
