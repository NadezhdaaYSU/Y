Require Import Rup Cnf Case Words Pack P_w545 List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_w545 : unsat (word_formula (5,4,5)).
Proof. apply (check_packed_sound _ w545). vm_compute. reflexivity. Qed.
