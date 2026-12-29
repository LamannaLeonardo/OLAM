from unified_planning.environment import Environment, get_environment

# Use the unified planning global environment: replacing it would make the problems and
# simulators created before importing olam incompatible with the ones created afterwards
ENV = get_environment()


def get_env() -> Environment:
    return ENV
