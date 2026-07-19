from django.db.models import Q
from django.http import Http404
from rest_framework import status
from rest_framework.decorators import action
from rest_framework.response import Response
import uuid

from assessments.serializers import AssessmentAssetSerializer
from assessments.services import create_ai_readiness_assessment
from base_assets.views import BaseAssetViewSet
from file_assets import serializers as file_asset_serializers
from file_assets.models import FileAssetCreationRequest
from file_assets.services.s3storage import S3StorageService
from . import models
from . import serializers


class DatasetAssetViewSet(BaseAssetViewSet):
    serializer_class = serializers.DatasetAssetSerializer
    model_class = models.DatasetAsset

    def __init__(self, **kwargs):
        self.s3_service = S3StorageService()
        super().__init__(**kwargs)

    def _get_visible_dataset(self):
        lookup_url_kwarg = self.lookup_url_kwarg or self.lookup_field
        lookup_value = self.kwargs[lookup_url_kwarg]
        query_filters = (
            Q(owner=self.request.user)
            | Q(shared_with_users=self.request.user)
            | Q(shared_with_scopes__isnull=False)
        )
        try:
            return (
                self.model_class.objects
                .filter(query_filters)
                .distinct()
                .get(**{self.lookup_field: lookup_value})
            )
        except self.model_class.DoesNotExist as exc:
            raise Http404 from exc

    @action(
        methods=['post'],
        detail=False,
        serializer_class=file_asset_serializers.PresignRequestSerializer,
    )
    def presign(self, request):
        serializer = file_asset_serializers.PresignRequestSerializer(data=request.data)

        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        filename = serializer.validated_data['filename'].replace('/', '_')
        content_type = serializer.validated_data['content_type']
        filename = models.DatasetAsset.data_file.field.generate_filename(
            None,
            f'{uuid.uuid4()}_{filename}',
        )

        key, url = self.s3_service.generate_presigned_upload_url(
            filename,
            content_type,
        )
        FileAssetCreationRequest.objects.create(file=key)

        return Response({
            'key': key,
            'url': url,
        })

    @action(methods=['post'], detail=True, url_path='analyze-ai-readiness')
    def analyze_ai_readiness(self, request, pk=None):
        dataset = self._get_visible_dataset()
        if dataset.data_type != 'Language':
            return Response(
                {'data_type': ['Only Language datasets are supported.']},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            assessment = create_ai_readiness_assessment(dataset, request.user)
        except (FileNotFoundError, ValueError) as exc:
            return Response(
                {'detail': str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        serializer = AssessmentAssetSerializer(
            assessment,
            context=self.get_serializer_context(),
        )
        return Response(serializer.data, status=status.HTTP_201_CREATED)
