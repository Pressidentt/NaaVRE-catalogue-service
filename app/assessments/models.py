from django.db import models

from base_assets.models import BaseAsset
from datasets.models import DatasetAsset
from ml_models.models import MLModelAsset


class AssessmentAsset(BaseAsset):
    AI_READINESS = 'ai_readiness'
    COMPATIBILITY = 'compatibility'
    ASSESSMENT_TYPE_CHOICES = {
        AI_READINESS: 'AI readiness',
        COMPATIBILITY: 'Compatibility',
    }

    assessment_type = models.CharField(
        max_length=100,
        choices=ASSESSMENT_TYPE_CHOICES,
        default=AI_READINESS,
    )
    result_file = models.FileField(upload_to='files/', unique=True)
    dataset = models.ForeignKey(
        DatasetAsset,
        related_name='assessments',
        on_delete=models.CASCADE,
    )
    model = models.ForeignKey(
        MLModelAsset,
        related_name='assessments',
        blank=True,
        null=True,
        on_delete=models.CASCADE,
    )
    analyzer_name = models.CharField(max_length=100)
    analyzer_version = models.CharField(max_length=50, blank=True)

    def delete(self, *args, **kwargs):
        result_file_name = self.result_file.name
        super().delete(*args, **kwargs)
        if result_file_name:
            self.result_file.storage.delete(result_file_name)

    def __str__(self):
        return f'{self.title} ({self.assessment_type})'
