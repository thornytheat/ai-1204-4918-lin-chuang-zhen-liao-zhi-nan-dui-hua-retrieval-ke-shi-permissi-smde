"""Public facade for M3 department/rank/clearance ACL pre-filtering with deterministic conflict resolution."""

from clinical_rag_guard.change_receipts import ChangeReceipt
from clinical_rag_guard.dept_acl_prefilter.contracts import (
    AclConflictRecord,
    AclDecision,
    AclPermissionChangeResult,
    AclPrefilterResult,
    AclResourceDescriptor,
    AclRule,
    AclRuleMutationResult,
    DoctorIdentity,
)
from clinical_rag_guard.dept_acl_prefilter.service import DEFAULT_ACL_ENTRY_ID, DeptAclPrefilterService

__all__ = [
    "AclConflictRecord",
    "AclDecision",
    "AclPermissionChangeResult",
    "AclPrefilterResult",
    "AclResourceDescriptor",
    "AclRule",
    "AclRuleMutationResult",
    "ChangeReceipt",
    "DEFAULT_ACL_ENTRY_ID",
    "DeptAclPrefilterService",
    "DoctorIdentity",
]
