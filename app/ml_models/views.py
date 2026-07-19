from django.db.models import Q
from django.http import Http404
from rest_framework import status
from rest_framework.decorators import action
from rest_framework import serializers as drf_serializers
from rest_framework.response import Response
import uuid

from assessments.serializers import AssessmentAssetSerializer
from assessments.services import create_compatibility_assessment
from base_assets.views import BaseAssetViewSet
from datasets.models import DatasetAsset
from file_assets import serializers as file_asset_serializers
from file_assets.models import FileAssetCreationRequest
from file_assets.services.s3storage import S3StorageService
from . import models
from . import serializers


class CompatibilityAnalysisRequestSerializer(drf_serializers.Serializer):
    dataset = drf_serializers.CharField()


class MLModelAssetViewSet(BaseAssetViewSet):
    serializer_class = serializers.MLModelAssetSerializer
    model_class = models.MLModelAsset

    def __init__(self, **kwargs):
        self.s3_service = S3StorageService()
        super().__init__(**kwargs)

    @staticmethod
    def _visible_asset_filters(user):
        return (
            Q(owner=user)
            | Q(shared_with_users=user)
            | Q(shared_with_scopes__isnull=False)
        )

    def _get_visible_model(self):
        lookup_url_kwarg = self.lookup_url_kwarg or self.lookup_field
        lookup_value = self.kwargs[lookup_url_kwarg]
        try:
            return (
                self.model_class.objects
                .filter(self._visible_asset_filters(self.request.user))
                .distinct()
                .get(**{self.lookup_field: lookup_value})
            )
        except self.model_class.DoesNotExist as exc:
            raise Http404 from exc

    def _get_visible_dataset(self, dataset_ref):
        dataset_id = str(dataset_ref).rstrip('/').split('/')[-1]
        try:
            return (
                DatasetAsset.objects
                .filter(self._visible_asset_filters(self.request.user))
                .distinct()
                .get(pk=dataset_id)
            )
        except DatasetAsset.DoesNotExist as exc:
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
        filename = models.MLModelAsset.model_file.field.generate_filename(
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

    @action(methods=['post'], detail=True, url_path='analyze-compatibility')
    def analyze_compatibility(self, request, pk=None):
        serializer = CompatibilityAnalysisRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        model = self._get_visible_model()
        dataset = self._get_visible_dataset(serializer.validated_data['dataset'])

        try:
            assessment = create_compatibility_assessment(
                model=model,
                dataset=dataset,
                user=request.user,
            )
        except (FileNotFoundError, ValueError, TypeError) as exc:
            return Response(
                {'detail': str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        response_serializer = AssessmentAssetSerializer(
            assessment,
            context=self.get_serializer_context(),
        )
        return Response(response_serializer.data, status=status.HTTP_201_CREATED)
