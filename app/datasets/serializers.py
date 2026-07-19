from django.db.models import Q
from rest_framework import serializers

from base_assets.serializers import BaseAssetSerializer
from file_assets.models import FileAssetCreationRequest
from file_assets.serializers import key_exists_in_s3
from . import models


def key_does_not_exist_in_dataset(key):
    qs = models.DatasetAsset.objects.filter(Q(data_file=key) | Q(metadata_file=key))
    if qs.exists():
        raise serializers.ValidationError(
            'a dataset asset record with this key already exists in the database'
        )


class DatasetAssetSerializer(BaseAssetSerializer):
    data_key = serializers.CharField(
        write_only=True,
        validators=[key_exists_in_s3, key_does_not_exist_in_dataset],
    )
    metadata_key = serializers.CharField(
        write_only=True,
        validators=[key_exists_in_s3, key_does_not_exist_in_dataset],
    )

    class Meta(BaseAssetSerializer.Meta):
        model = models.DatasetAsset
        fields = '__all__'
        read_only_fields = ['data_file', 'metadata_file']

    def validate(self, attrs):
        if attrs.get('data_key') == attrs.get('metadata_key'):
            raise serializers.ValidationError(
                'dataset and metadata files must use different keys'
            )
        return super().validate(attrs)

    def create(self, validated_data):
        data_key = validated_data.pop('data_key')
        metadata_key = validated_data.pop('metadata_key')

        dataset_asset = super().create(validated_data)
        dataset_asset.data_file.name = data_key
        dataset_asset.metadata_file.name = metadata_key
        dataset_asset.save()

        FileAssetCreationRequest.objects.filter(
            file__in=[data_key, metadata_key]
        ).delete()
        return dataset_asset
