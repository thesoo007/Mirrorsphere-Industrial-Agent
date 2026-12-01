# Security Policy

## Secrets

Do not commit API keys, Agent tokens, passwords, private endpoint credentials, or local production configuration.

Use environment variables:

- `DEEPSEEK_API_KEY`
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `ZHIPU_API_KEY`
- `BAIDU_API_KEY`
- `BAIDU_SECRET_KEY`
- `AGENT_TOKEN`

If a credential has ever been committed or included in a distributed archive, rotate it before publishing the repository.

## Runtime Data

Do not publish:

- task memories
- scene snapshots and keyframes
- SQLite databases
- logs containing local paths or network addresses
- Unity or ROS build artifacts

## Safety Boundary

This project is a controlled simulation prototype. It does not replace emergency stops, safety doors, PLCs, or other hardware safety controls.

## Reporting

Do not disclose a suspected vulnerability in a public issue. Contact the repository maintainer privately with reproduction details.
