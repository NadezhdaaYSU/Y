Require Import Rup Cnf Case Words Pack P_c4_0f List NArith. Import ListNotations. Local Open Scope N_scope.
Theorem u_c4_0f : unsat (c4_formula 0 false).
Proof. apply (check_packed_sound _ c4_0f). vm_compute. reflexivity. Qed.
