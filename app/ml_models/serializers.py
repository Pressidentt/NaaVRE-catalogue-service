from django.db.models import Q
from rest_framework import serializers

from base_assets.serializers import BaseAssetSerializer
from file_assets.models import FileAssetCreationRequest
from file_assets.serializers import key_exists_in_s3
from . import models


def key_does_not_exist_in_ml_model(key):
    qs = models.MLModelAsset.objects.filter(
        Q(model_file=key) | Q(metadata_file=key) | Q(weights_file=key)
    )
    if qs.exists():
        raise serializers.ValidationError(
            'a model asset record with this key already exists in the database'
        )


class MLModelAssetSerializer(BaseAssetSerializer):
    model_key = serializers.CharField(
        write_only=True,
        validators=[key_exists_in_s3, key_does_not_exist_in_ml_model],
    )
    metadata_key = serializers.CharField(
        write_only=True,
        validators=[key_exists_in_s3, key_does_not_exist_in_ml_model],
    )
    weights_key = serializers.CharField(
        write_only=True,
        required=False,
        allow_blank=True,
        allow_null=True,
        validators=[key_exists_in_s3, key_does_not_exist_in_ml_model],
    )

    class Meta(BaseAssetSerializer.Meta):
        model = models.MLModelAsset
        fields = '__all__'
        read_only_fields = ['model_file', 'metadata_file', 'weights_file']

    def validate(self, attrs):
        keys = [
            key for key in [
                attrs.get('model_key'),
                attrs.get('metadata_key'),
                attrs.get('weights_key'),
            ] if key
        ]
        if len(keys) != len(set(keys)):
            raise serializers.ValidationError(
                'model, metadata, and weights files must use different keys'
            )
        return super().validate(attrs)

    def create(self, validated_data):
        model_key = validated_data.pop('model_key')
        metadata_key = validated_data.pop('metadata_key')
        weights_key = validated_data.pop('weights_key', None)

        model_asset = super().create(validated_data)
        model_asset.model_file.name = model_key
        model_asset.metadata_file.name = metadata_key
        if weights_key:
            model_asset.weights_file.name = weights_key
        model_asset.save()

        keys = [model_key, metadata_key]
        if weights_key:
            keys.append(weights_key)
        FileAssetCreationRequest.objects.filter(file__in=keys).delete()
        return model_asset
