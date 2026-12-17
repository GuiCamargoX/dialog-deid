"""
DIALOG-DeID Command Line Interface.

Unified entry point for all pipeline commands.
"""

import click
import os
import subprocess

from dialog_deid.core.executor import environment
from dialog_deid.core.recipe import BACKENDS, Recipe
from dialog_deid.utils.resources import RESOURCE_ROOT

from .asr import asr
from .diarize import diarize
from .role_map import role_map
from .pii import pii


@click.group()
@click.version_option(version="1.0.0", prog_name="dialog-deid")
def cli():
    """
    DIALOG-DeID: Dialogue transcription and de-identification.

    Transcribe conversations, label speakers, optionally assign roles,
    and detect and redact personal information.

    \b
    Example usage:
        dialog-deid asr whisperx --input-dir data/audio --output-dir data/transcripts
        dialog-deid diarize --input-dir data/audio --transcript-dir data/transcripts --output-dir data/diarized
        dialog-deid role-map --input-dir data/diarized --output-dir data/role_mapped
        dialog-deid pii extract -i data/role_mapped -o data/pii_annotations -m presidio
        dialog-deid pii redact -i data/pii_annotations -o data/pii_redacted
    """
    pass


# Register subcommands
cli.add_command(asr)
cli.add_command(diarize)
cli.add_command(role_map)
cli.add_command(pii)


@cli.command()
@click.argument("backends", nargs=-1, type=click.Choice(BACKENDS))
@click.option("--pipeline", help="Built-in recipe name or YAML path.")
@click.option("--offline", is_flag=True, help="Use only locally cached packages and Python.")
def install(backends, pipeline, offline):
    """Install independent locked worker environments with uv."""
    if bool(backends) == bool(pipeline):
        raise click.UsageError("Specify backend names or --pipeline, exclusively.")
    if pipeline:
        import yaml
        try:
            backends = [stage.processor for stage in Recipe.load(pipeline).stages]
        except (OSError, ValueError, yaml.YAMLError):
            raise click.ClickException("Cannot load pipeline recipe.") from None
    for name in dict.fromkeys(backends):
        click.echo(f"Installing {name}...")
        project = RESOURCE_ROOT / "environments" / name
        command = ["uv", "sync", "--locked", "--project", str(project)]
        if offline:
            command.append("--offline")
        try:
            subprocess.run(
                command, check=True,
                env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment(name))},
            )
        except FileNotFoundError:
            raise click.ClickException("Install uv or the dialog-deid[isolated] extra.") from None
        except subprocess.CalledProcessError:
            raise click.ClickException(f"Installation failed for {name}.") from None


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
