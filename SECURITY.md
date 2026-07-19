# Security and privacy

Do not report suspected credentials or private endpoints in a public issue.
Use a private repository security advisory instead.

The repository must not contain:

- API keys, authorization headers, cookies, or access tokens;
- personal names, email addresses, affiliations, or workstation paths;
- private endpoint domains or provider-specific routing configuration;
- manuscripts, review correspondence, unpublished results, raw datasets, or
  generated model outputs.

Runtime credentials are read from environment variables. Local provider
configuration should use a `configs/*private*.yaml` filename and must remain
untracked. If a credential is ever committed, revoke it immediately; deleting
the file in a later commit does not remove it from Git history.
