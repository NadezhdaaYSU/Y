Require Import NArith Gk F1data Edata.
Local Open Scope N_scope.
Lemma gk_e : gk 15 15 (4,5,5) e_groups = true. Proof. vm_compute. reflexivity. Qed.
