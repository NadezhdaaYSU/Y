Require Import Rup Cnf Case Words Pack P_c4_1f List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_c4_1f : unsat (c4_formula 1 false).
Proof. apply (check_packed_sound _ c4_1f). vm_compute. reflexivity. Qed.
