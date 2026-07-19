from django.db import models

from base_assets.models import BaseAsset


ASSET_TYPE_CHOICES = {
    'Image': 'Image',
    'Language': 'Language',
}


class MLModelAsset(BaseAsset):
    model_file = models.FileField(upload_to='files/', unique=True)
    metadata_file = models.FileField(upload_to='files/', unique=True)
    weights_file = models.FileField(upload_to='files/', blank=True, null=True)
    model_type = models.CharField(
        max_length=100, choices=ASSET_TYPE_CHOICES, default='Language'
    )
    metadata_type = models.CharField(
        max_length=100, choices=ASSET_TYPE_CHOICES, default='Language'
    )
    version = models.IntegerField(default=1)

    def delete(self, *args, **kwargs):
        model_file_name = self.model_file.name
        metadata_file_name = self.metadata_file.name
        weights_file_name = self.weights_file.name
        super().delete(*args, **kwargs)
        for file_name in [model_file_name, metadata_file_name, weights_file_name]:
            if file_name:
                self.model_file.storage.delete(file_name)

    def __str__(self):
        return f'{super().__str__()} (v{self.version})'
