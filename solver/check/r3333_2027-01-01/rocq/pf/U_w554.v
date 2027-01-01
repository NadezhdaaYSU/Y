Require Import Rup Cnf Case Words Pack P_w554 List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_w554 : unsat (word_formula (5,5,4)).
Proof. apply (check_packed_sound _ w554). vm_compute. reflexivity. Qed.
