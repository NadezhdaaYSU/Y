Require Import NArith Gk F1data Edata.
Local Open Scope N_scope.
Lemma gk_b : gk 15 16 (5,4,5) f1_groups = true. Proof. vm_compute. reflexivity. Qed.
