import argparse
import yaml


def get_params(prog: str = "inverse_localizer"):
    """
    Get the parameters for the inverse localizer
    """

    def add_to_parser(parser, arg_name, value):
        parser.add_argument("--" + arg_name, default=value)

    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--data_config", type=str)
    parser.add_argument("--model_config", type=str)
    parser.add_argument("--train_config", type=str)

    namespace, extra = parser.parse_known_args()

    # add arguments from all configs
    configs = [namespace.data_config, namespace.model_config, namespace.train_config]
    for config in configs:
        config_dict = yaml.safe_load(open(config))
        for key, value in config_dict.items():
            add_to_parser(parser, key, value)

    return parser.parse_args()
