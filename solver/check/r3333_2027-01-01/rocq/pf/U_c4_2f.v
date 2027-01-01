Require Import Rup Cnf Case Words Pack P_c4_2f List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_c4_2f : unsat (c4_formula 2 false).
Proof. apply (check_packed_sound _ c4_2f). vm_compute. reflexivity. Qed.
