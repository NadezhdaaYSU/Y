Require Import Rup Cnf Case Words Pack P_w455 List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_w455 : unsat (word_formula (4,5,5)).
Proof. apply (check_packed_sound _ w455). vm_compute. reflexivity. Qed.
