Require Import Rup Cnf Case Words Pack P_w555 List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_w555 : unsat (word_formula (5,5,5)).
Proof. apply (check_packed_sound _ w555). vm_compute. reflexivity. Qed.
