Require Import List NArith Gk F1data Edata Cover2 Ticket. Require Gka Gkb Gkc Gke.
Import ListNotations. Local Open Scope N_scope.
Lemma f1_present : all_present f1_groups 15 16 shapes3 = true. Proof. vm_compute. reflexivity. Qed.
Lemma e_present : sym_present e_groups 15 4 5 = true. Proof. vm_compute. reflexivity. Qed.
Lemma f1_only : only shapes3 f1_groups = true. Proof. vm_compute. reflexivity. Qed.
Lemma e_only : only [(4,5,5)] e_groups = true. Proof. vm_compute. reflexivity. Qed.
Theorem f1_fine : groups_fine 15 16 f1_groups.
Proof. apply (gk_fine _ _ shapes3); [exact f1_only|]. intros s [<-|[<-|[<-|[]]]]; [exact Gka.gk_a|exact Gkb.gk_b|exact Gkc.gk_c]. Qed.
Theorem e_fine : groups_fine 15 15 e_groups.
Proof. apply (gk_fine _ _ [(4,5,5)]); [exact e_only|]. intros s [<-|[]]. exact Gke.gk_e. Qed.
