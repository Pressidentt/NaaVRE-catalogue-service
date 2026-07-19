from django.db import models

from base_assets.models import BaseAsset


ASSET_TYPE_CHOICES = {
    'Image': 'Image',
    'Language': 'Language',
}


class DatasetAsset(BaseAsset):
    data_file = models.FileField(upload_to='files/', unique=True)
    metadata_file = models.FileField(upload_to='files/', unique=True)
    data_type = models.CharField(
        max_length=100, choices=ASSET_TYPE_CHOICES, default='Language'
    )
    metadata_type = models.CharField(
        max_length=100, choices=ASSET_TYPE_CHOICES, default='Language'
    )

    def delete(self, *args, **kwargs):
        data_file_name = self.data_file.name
        metadata_file_name = self.metadata_file.name
        super().delete(*args, **kwargs)
        for file_name in [data_file_name, metadata_file_name]:
            if file_name:
                self.data_file.storage.delete(file_name)
