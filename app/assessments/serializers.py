from base_assets.serializers import BaseAssetSerializer

from . import models


class AssessmentAssetSerializer(BaseAssetSerializer):
    class Meta(BaseAssetSerializer.Meta):
        model = models.AssessmentAsset
        fields = '__all__'
        read_only_fields = [
            'assessment_type',
            'result_file',
            'dataset',
            'model',
            'analyzer_name',
            'analyzer_version',
        ]
