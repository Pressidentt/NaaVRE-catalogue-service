import json
import tempfile
import uuid
from pathlib import Path

from django.core.files.base import ContentFile
from django.utils import timezone

from datasets.models import DatasetAsset
from ml_models.models import MLModelAsset
from .analyzers.text_analyzer_service import analyze_text_dataset
from .models import AssessmentAsset


AI_READINESS_ANALYZER_NAME = 'text_ai_readiness'
AI_READINESS_ANALYZER_VERSION = '1.2'
COMPATIBILITY_ANALYZER_NAME = 'model_dataset_compatibility'
COMPATIBILITY_ANALYZER_VERSION = '0.1'


def _copy_field_file_to_path(field_file, destination: Path):
    with field_file.open('rb') as source, destination.open('wb') as target:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            target.write(chunk)


def create_ai_readiness_assessment(
    dataset: DatasetAsset,
    user,
) -> AssessmentAsset:
    suffix = Path(dataset.data_file.name).suffix
    result_filename = (
        f'{uuid.uuid4()}_{dataset.id}_ai_readiness_assessment.json'
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        dataset_path = tmpdir_path / f'dataset{suffix}'
        result_path = tmpdir_path / 'result.json'

        _copy_field_file_to_path(dataset.data_file, dataset_path)
        report = analyze_text_dataset(
            train_file=dataset_path,
            output_path=result_path,
            dataset_name=str(dataset.id),
            text_field='text',
            max_texts=3000,
        )

        generated_at = timezone.now().strftime('%Y-%m-%d %H:%M:%S')
        assessment = AssessmentAsset(
            title=f'{dataset.title} AI readiness {generated_at}',
            description=json.dumps(report.get('readiness_score', {})),
            owner=user,
            virtual_lab=dataset.virtual_lab,
            assessment_type=AssessmentAsset.AI_READINESS,
            dataset=dataset,
            analyzer_name=AI_READINESS_ANALYZER_NAME,
            analyzer_version=AI_READINESS_ANALYZER_VERSION,
        )
        assessment.result_file.save(
            result_filename,
            ContentFile(result_path.read_bytes()),
            save=False,
        )
        assessment.save()
        return assessment


def create_compatibility_assessment(
    model: MLModelAsset,
    dataset: DatasetAsset,
    user,
) -> AssessmentAsset:
    from .analyzers.local_compatibility_analyzer import (
        analyze_compatibility_files,
        serialize_assessment,
    )

    result_filename = (
        f'{uuid.uuid4()}_{model.id}_{dataset.id}_compatibility_assessment.json'
    )
    config_path = Path(__file__).parent / 'analyzers' / 'compatibility_config.yaml'

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        model_metadata_path = tmpdir_path / (
            f'model_metadata{Path(model.metadata_file.name).suffix}'
        )
        dataset_metadata_path = tmpdir_path / (
            f'dataset_metadata{Path(dataset.metadata_file.name).suffix}'
        )

        _copy_field_file_to_path(model.metadata_file, model_metadata_path)
        _copy_field_file_to_path(dataset.metadata_file, dataset_metadata_path)

        result = analyze_compatibility_files(
            model_path=model_metadata_path,
            dataset_paths=[dataset_metadata_path],
            config_path=config_path,
            semantic_mode='lexical',
        )
        result_text = serialize_assessment(result, output_format='json')

        generated_at = timezone.now().strftime('%Y-%m-%d %H:%M:%S')
        assessment = AssessmentAsset(
            title=f'{model.title} / {dataset.title} compatibility {generated_at}',
            description=json.dumps(result.get('compatibility_result', {})),
            owner=user,
            virtual_lab=model.virtual_lab or dataset.virtual_lab,
            assessment_type=AssessmentAsset.COMPATIBILITY,
            dataset=dataset,
            model=model,
            analyzer_name=COMPATIBILITY_ANALYZER_NAME,
            analyzer_version=COMPATIBILITY_ANALYZER_VERSION,
        )
        assessment.result_file.save(
            result_filename,
            ContentFile(result_text.encode('utf-8')),
            save=False,
        )
        assessment.save()
        return assessment
