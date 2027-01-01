Require Import Rup Cnf Case Words Pack P_c4_1t List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_c4_1t : unsat (c4_formula 1 true).
Proof. apply (check_packed_sound _ c4_1t). vm_compute. reflexivity. Qed.
