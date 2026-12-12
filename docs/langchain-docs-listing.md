# LangChain docs listing form (langchain-opami, TypeScript)

Rules read on 2026-12-12 from `langchain-ai/docs`: `src/oss/contributing/integrations-langchain.mdx` and `.github/ISSUE_TEMPLATE/06-integration-submission.yml`. Packages under 50,000 monthly downloads are listed through the Integration listing issue form. A maintainer applies the `integration-run` label and automation opens the docs PR. Manual listing PRs are closed. The package is published: `npm view langchain-opami@0.1.0 version` prints `0.1.0`.

## Form values

| Field id | Value |
| --- | --- |
| `title` | [integration]: langchain-opami (TypeScript) |
| `display_name` | opamiProtectMiddleware |
| `language` | TypeScript |
| `component` | middleware |
| `npm_package` | langchain-opami |
| `docs_url` | https://github.com/opamiai/langchain-opami-js#readme |
| `github_repo` | opamiai/langchain-opami-js |
| `provider_description` | Opami Protect replaces private data in prompts with placeholders before the model call and puts the real details back in the answer. |
| `pypi_package` | (empty; this form is for the TypeScript package) |
| `capability_notes` | (empty; optional, and it only applies to chat or vectorstores) |
| `confirmations` | Tick "The package is already published on PyPI and/or npm." (required; GitHub cannot prefill a checkbox, so tick it by hand) |

The provider description is 132 characters (limit 160).

## Prefilled URL

https://github.com/langchain-ai/docs/issues/new?template=06-integration-submission.yml&title=%5Bintegration%5D%3A%20langchain-opami%20%28TypeScript%29&display_name=opamiProtectMiddleware&language=TypeScript&component=middleware&npm_package=langchain-opami&docs_url=https%3A%2F%2Fgithub.com%2Fopamiai%2Flangchain-opami-js%23readme&github_repo=opamiai%2Flangchain-opami-js&provider_description=Opami%20Protect%20replaces%20private%20data%20in%20prompts%20with%20placeholders%20before%20the%20model%20call%20and%20puts%20the%20real%20details%20back%20in%20the%20answer.

Opening it fills the title and every field above. Only the confirmation checkbox is left to tick.

## Who files it and who answers

- The Orch session submits the prefilled form in the browser as the Opami GitHub account, signed in as `opami-ai`. It is not filed with `gh` or the API (decision 9222).
- An agent answers maintainer questions on the issue the same day.
- Anything about price, licence terms or support goes to Greg.
- Claims stay within the package README.
