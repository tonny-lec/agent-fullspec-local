package agent.authz

import rego.v1

default allow := false

deny contains "missing_actor_or_resource" if {
	not valid_shape
}

valid_shape if {
	is_string(input.actor.tenant_id)
	input.actor.tenant_id != ""
	is_string(input.actor.role)
	input.actor.role != ""
	is_string(input.resource.tenant_id)
	input.resource.tenant_id != ""
	is_string(input.resource.sensitivity)
	input.resource.sensitivity != ""
	is_string(input.action_type)
	input.action_type != ""
	is_string(input.risk_level)
	input.risk_level != ""
}

deny contains "tenant_mismatch" if {
	valid_shape
	input.actor.tenant_id != input.resource.tenant_id
}

deny contains "insufficient_role" if {
	valid_shape
	input.actor.role == "viewer"
	input.action_type == "execute"
}

deny contains "restricted_resource" if {
	valid_shape
	input.resource.sensitivity == "restricted"
	input.actor.role == "viewer"
}

deny contains "human_approval_required" if {
	valid_shape
	input.action_type == "execute"
	input.risk_level == "high"
	input.human_approved != true
}

allow if {
	valid_shape
	count(deny) == 0
}

decision := {
	"allow": allow,
	"reasons": sort([r | some r in deny]),
}
