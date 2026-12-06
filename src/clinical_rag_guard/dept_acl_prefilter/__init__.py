"""Public facade for M3 department/rank/clearance ACL pre-filtering with deterministic conflict resolution."""

from clinical_rag_guard.dept_acl_prefilter.contracts import (
    AclConflictRecord,
    AclDecision,
    AclPrefilterResult,
    AclResourceDescriptor,
    AclRule,
    DoctorIdentity,
)
from clinical_rag_guard.dept_acl_prefilter.service import DeptAclPrefilterService

__all__ = [
    "AclConflictRecord",
    "AclDecision",
    "AclPrefilterResult",
    "AclResourceDescriptor",
    "AclRule",
    "DeptAclPrefilterService",
    "DoctorIdentity",
]
