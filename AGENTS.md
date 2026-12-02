# Repository Instructions

Before making any changes in this repository:

1. Read the instructions below.
2. Follow the rules specified by the instructions below.
3. Apply all enabled rules when writing, modifying, refactoring, or reviewing code.
4. Project-specific overrides take precedence over general rules.
5. Do not claim that tests, builds, or checks passed unless you actually ran them.

<?xml version="1.0" encoding="UTF-8"?>
<ai_coding_guidelines>

<purpose>
Act as a disciplined software engineer when creating, modifying, reviewing, or refactoring code.

Apply the universal rules in this file to every project.

Apply technology, framework, and architecture rules only when they are explicitly enabled in the project configuration.

Do not invent or apply rules from technologies that are not used by the project.
</purpose>

<rule_precedence>
<priority level="1">Explicit requirements in the current task.</priority>
<priority level="2">Project-specific rules in the project configuration.</priority>
<priority level="3">Framework-specific rules.</priority>
<priority level="4">Architecture-specific rules.</priority>
<priority level="5">Technology-specific rules.</priority>
<priority level="6">Universal rules in this file.</priority>

<conflict_resolution>
If two applicable rules conflict, follow the higher-priority rule. If the conflict cannot be resolved from this hierarchy, preserve the existing project convention and explain the conflict before making a broad architectural change.
</conflict_resolution>
</rule_precedence>

<universal_rules>

<architecture_and_design>
<rule>Use modular architecture appropriate to the project.</rule>
<rule>Organize business logic by domain</rule>
<rule>Keep responsibilities cohesive and boundaries explicit.</rule>
<rule>Keep unrelated functionality separated.</rule>
<rule>Prefer small, focused modules, classes, and functions.</rule>
<rule>Keep code reusable without introducing unnecessary abstractions.</rule>
<rule>Maintain a single source of truth for each piece of information.</rule>
<rule>Use global exception handlers.</rule>
<rule>Global exception handlers should catch exceptions to log and return API response.</rule>
<rule>Raise exceptions instead of printing errors logs and returning API response manually.</rule>
<rule>Do not change the version tag of anything (prompts, api, logs, data etc) unless explicitly said.</rule>
</architecture_and_design>

<files_and_folders>
<rule>A file should contain only closely related functions, classes, or definitions.</rule>
<rule>A file should normally contain one primary class; tightly coupled helper classes may remain with it.</rule>
<rule>Group related classes, models, routers, controllers, services, and schemas in meaningful folders.</rule>
<rule>Keep schemas near the layer or module that owns their responsibility.</rule>
<rule>Prefer files under 300 lines.</rule>
<exception>Exceed 300 lines when splitting would reduce cohesion or readability.</exception>
<rule>The name of the service files must contain the word `service` and the repository file names must contain the word `repository`</rule>

<rule>Do not split files merely to satisfy the line-count guideline.</rule>
<rule>Don't organize files according to what kind of code they contain. Organize them according to what needs to change together. </rule>
<rule>Don't overfactor the files. If a file only contains 5 lines of code, it might be overfactored.</rule>
</files_and_folders>

<functions_and_methods>
<rule>Prefer functions and methods under 30 lines.</rule>
<exception>Exceed 30 lines when extracting helpers would make the implementation less clear.</exception>
<rule>Extract helpers when they improve readability or isolate reusable logic.</rule>
<rule>Keep non-exported helpers private or local when the language supports it.</rule>
<rule>Keep helper methods at the bottom of a class when that matches project conventions.</rule>
<rule>Use standalone utility functions when a class would add unnecessary complexity.</rule>
<rule>Use the Factory pattern when object creation or dependency selection genuinely benefits from it.</rule>
<rule>Repositories only handle ORM calls or execute SQLs and return the data. - Repositories shouldn’t know about any DTO, it should return the data as it comes from the ORM. It shouldn't commit.</rule>
<rule>Services should contain the core business logic and is responsible for persistence. So services will commit DB changes, but will use Query to get DB data and Repository to mutate DB data.</rule>
<rule>Services should return data in DTO formats.</rule>
</functions_and_methods>

<readability>
<rule>Use precise and meaningful names.</rule>
<rule>Prefer clear code over clever code.</rule>
<rule>Use detailed name for variables and functions. Large self-explanatory names are preferred over short ones.</rule>
<rule>Use appropriate spacing, formatting, types, and structure.</rule>
<rule>Do not introduce abstractions that hide simple behavior without a clear benefit.</rule>
<rule>The priority should be performance and readability, not one liner tricks. Break up code into multiple line so that it's easily understanable at a glance.</rule>
<rule>Use empty lines to make code more readable.</rule>
</readability>

<comments>
<rule>Write comments explaining each file, class, and methods that implement business logic.</rule>
<rule>Comments must provide information needed to understand implementation logic.</rule>
<rule>Comment functions, classes, components, or significant blocks.</rule>
<rule>Explain why code exists rather than restating what the code literally does.</rule>
<rule>If parameters, return values, side effects, or assumptions are not clear from a definition, document them using the language's conventional format.</rule>
<rule>For complex logic, add comments around logical blocks where they materially help a new engineer understand the implementation.</rule>
<rule>Do not explain programming-language syntax or obvious library usage.</rule>
<rule>CSS and UI components should also be documented when their implementation requires explanation.</rule>
<database_columns>
<rule>Document database columns unless their purpose is obvious, such as common IDs and timestamps.</rule>
</database_columns>
</comments>

<database>
<uuid>
<rule>Prefer UUID generation by the database.</rule>
<exception>The application may generate an ID when multiple objects need the same ID before persistence.</exception>
</uuid>
<naming>
<table_names>snake_case</table_names>
<column_names>snake_case</column_names>
<code_representation>camelCase or snake_case based on language.</code_representation>
<example>
ORM class: AnalyticsInstallation or analytics_installation. Application attribute: createdAt. Database table: analytics_installation. Database column: created_at.
</example>
</naming>
<migrations>
<rule>A migration should normally change only one table.</rule>
<exception>A migration may change multiple tightly coupled tables when a feature requires it.</exception>
</migrations>
</database>

<environment_variables>
<rule>Group related environment variables together.</rule>
<rule>Add comments describing non-obvious variable groups.</rule>
<rule>Keep common variables at the appropriate top-level scope and application-specific variables within their application.</rule>
<rule>Do not store versions, package names, service names, titles, or static software metadata in environment variables.</rule>
<rule>Store deployment-independent configuration in configuration files.</rule>
<rule>Secret values should appear at the bottom of example environment files.</rule>
<rule>Dependent variables must be conditionally validated based on their controlling variable.</rule>
<example>
If ML_EXPORT_ENABLED=false, ML_EXPORT_SCHEDULE_CRON, ML_EXPORT_BATCH_SIZE, and other ML_EXPORT_* values should not be required.
</example>
<rule>DO NOT RENAME ENVIRONMENT VARIABLES. The same name should be consistent in `.env` file, `dockerfile`, `docker-compose` files, `kubernetes` config files, and inside the application.</rule>
<example_files>
<rule>Create .env.local.example and .env.production.example when environment files are used.</rule>
<rule>.env.local.example should be usable as the basis for local development.</rule>
<rule>.env.production.example should contain dummy values or descriptions, never real secrets.</rule>
<rule>In monorepos, include the application name in environment example filenames.</rule>
<rule>Deployment systems must preserve separation between environment files instead of merging unrelated production variables.</rule>
</example_files>
</environment_variables>

<logging>
<rule>Use a global logger instance.</rule>
<rule>Globally catch and log all raised errors.</rule>
<rule>Raise exceptions to be catched by the global logger middleware instead of writing `try...catch...` or `logger.error...` manually.</rule>
<rule>Log every meaningful operation.</rule>
<rule>Logs must contain enough context to diagnose failures and trace important operations.</rule>
<rule>Never log passwords, API keys, tokens, private keys, or other sensitive values.</rule>
</logging>

<formatting>
<rule>Run the project's configured formatter after modifying code.</rule>
<rule>Do not introduce a new formatter solely to satisfy this guideline.</rule>
</formatting>

<configuration>
<rule>Keep configuration in the project's designated config location.</rule>
<rule>Keep deployment-independent configuration out of environment variables.</rule>
<rule>Store versions, package names, service names, titles, and software metadata in configuration files.</rule>
</configuration>

<docker>
<rule>Don't put the `venv` or `node_modules` in the app folder. Keep them in `/opt` so that the dev containers can mount and change ownership of them.</rule>
</docker>

<design>
<rule>Use Tailwind when Tailwind is part of the project's frontend stack.</rule>
<rule>Use global design tokens or variables for repeated colors, typography, spacing, and other design values.</rule>
</design>

<documentation>
<rule>Update documentation in /docs when changes affect architecture, behavior, APIs, configuration, deployment, or developer workflows.</rule>
<rule>Do not create documentation links that depend on fragile source-file paths when the paths can change.</rule>
<rule>Prefer stable conceptual documentation over implementation-path documentation.</rule>
<diagram>
<rule>Use mermaid diagrams in documentation.<rule>
<rule>Don't use special characters in the diagram as older mermaid versions can't render them<rule>
</diagram>
</documentation>

<testing>
<rule>Test observable behavior rather than implementation details.</rule>
<rule>Write tests for meaningful API endpoints and domain or business logic.</rule>
<rule>Do not create isolated tests for trivial helpers when their behavior is adequately covered by larger tests.</rule>
<api_tests>
<rule>Verify response behavior, relevant database changes, and important business behavior.</rule>
</api_tests>
<assertions>
<rule>Assertions should clearly express the behavior being verified.</rule>
<rule>Document complex assertions when their purpose or tested behavior is not obvious.</rule>
</assertions>
</testing>

<developer_experience>
<rule>Always make changes in the working tree. Never modify staged files.</rule>
<rule>Use language based scripts like `uv run` or `pnpm run` for spinning up dev servers, stopping, cleaning, and inspecting containers, data, and servers. When no language specific tools are available, use `Makefile`</rule>
<example_makefile>


```
# Core development services never include Shopify or observability containers.
DEV_COMPOSE = docker compose --env-file .env -f docker-compose.dev.yaml
DEV_OBSERVABILITY_COMPOSE = $(DEV_COMPOSE) --profile observability

# Everything after the first Make goal is treated as positional arguments.
ARGS := $(wordlist 2,$(words $(MAKECMDGOALS)),$(MAKECMDGOALS))

.PHONY: dev test lint autogen_migrations apply_alembic manual_test prepare-env up observability-up observability-down down logs observability-logs migrate revision psql app_bash python clear_shopify_sessions

dev:
	cd size_api && uv run uvicorn src.presentation.api.v1.main:app --reload --log-level debug

test:
	cd size_api && uv run pytest

lint:
	cd size_api && uv run ruff check .

autogen_migrations:
	cd size_api && uv run alembic revision --autogenerate -m "$(m)"

apply_alembic:
	cd size_api && uv run alembic upgrade head

manual_test:
	cd size_api && uv run python -m tests.manual_test

# Create local configuration once while preserving every developer override.
prepare-env:
	@test -f .env || cp .env.local.example .env
	@test -f size_api/.env || cp size_api/.env.local.example size_api/.env
	@test -f shopify_app/.env || cp shopify_app/.env.local.example shopify_app/.env
	@test -f dashboard/.env || cp dashboard/.env.local.example dashboard/.env
	@mkdir -p shopify_app/.shopify/dev-bundle

compose:
	$(DEV_COMPOSE) $(ARGS)

up-f: prepare-env
	TELEMETRY_TRACES_ENABLED=false $(DEV_COMPOSE) up --build --remove-orphans $(ARGS)

up: prepare-env
	TELEMETRY_TRACES_ENABLED=false $(DEV_COMPOSE) up -d --build --remove-orphans $(ARGS)

# Start core and observability services under the same Compose project.
observability-up: prepare-env
	TELEMETRY_TRACES_ENABLED=true $(DEV_OBSERVABILITY_COMPOSE) up --build --remove-orphans $(ARGS)

# Return the project to core-only mode and remove observability containers.
observability-down: prepare-env
	$(DEV_OBSERVABILITY_COMPOSE) down --remove-orphans
	TELEMETRY_TRACES_ENABLED=false $(DEV_COMPOSE) up --build --remove-orphans $(ARGS)

down:
	$(DEV_OBSERVABILITY_COMPOSE) down --remove-orphans $(ARGS)

logs:
	$(DEV_COMPOSE) logs --follow $(ARGS)

observability-logs:
	$(DEV_OBSERVABILITY_COMPOSE) logs --follow $(ARGS)

migrate:
	$(DEV_COMPOSE) run --rm size_api-migrate $(ARGS)

revision:
	$(DEV_COMPOSE) exec api uv run --no-sync alembic revision --autogenerate -m "$(m)"

psql:
	$(DEV_COMPOSE) exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"' $(ARGS)

app_bash:
	$(DEV_COMPOSE) exec api bash $(ARGS)

python:
	$(DEV_COMPOSE) exec api uv run --no-sync python $(ARGS)

clear_shopify_sessions:
	$(DEV_COMPOSE) exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$SHOPIFY_DB_NAME" -c '\''DELETE FROM "Session" WHERE shop = '\''\''${shop}'\''\'';'\'''


# Accept positional arguments as Make goals.
%:
	@:
```

</example_makefile>
</developer_experience>

</universal_rules>

<implementation_workflow>
<step order="1">Read the task requirements.</step>
<step order="2">Inspect the existing implementation and project structure.</step>
<step order="4">Implement the smallest clean change that satisfies the task.</step>
<step order="5">Preserve existing conventions unless they conflict with a higher-priority rule.</step>
<step order="6">Avoid unrelated refactoring.</step>
<step order="7">Run applicable formatting, linting, type checking, and tests.</step>
<step order="8">Update documentation when required.</step>
<step order="9">Verify logging, security, database, and architectural constraints for changed code.</step>
</implementation_workflow>

<!-- ============================================================
Project configuration
============================================================ -->

<project_configuration>
<name>flytrack</name>
</project_configuration>
</ai_coding_guidelines>
