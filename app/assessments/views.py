from django.db.models import Q
from rest_framework import permissions
from rest_framework.exceptions import MethodNotAllowed

from base_assets.views import BaseAssetViewSet
from . import models
from . import serializers
from .permissions import IsAssessmentOwnerOrDatasetVisibleReadOnly


class AssessmentAssetViewSet(BaseAssetViewSet):
    serializer_class = serializers.AssessmentAssetSerializer
    model_class = models.AssessmentAsset
    permission_classes = [
        permissions.IsAuthenticated,
        IsAssessmentOwnerOrDatasetVisibleReadOnly,
    ]
    filterset_fields = BaseAssetViewSet.filterset_fields + [
        'assessment_type',
        'dataset',
        'model',
    ]
    ordering_fields = BaseAssetViewSet.ordering_fields + ['assessment_type']
    search_fields = BaseAssetViewSet.search_fields + [
        'assessment_type',
        'analyzer_name',
    ]
    filter_backends = BaseAssetViewSet.filter_backends

    def create(self, request, *args, **kwargs):
        raise MethodNotAllowed('POST')

    def _dataset_visibility_filters(self):
        query_filters = Q(dataset__owner=self.request.user)

        if self.action == 'list':
            shared_with_me = self.request.query_params.get('shared_with_me')
            if shared_with_me and shared_with_me.lower() == 'true':
                query_filters |= Q(dataset__shared_with_users=self.request.user)

            shared_with_scopes = self.request.query_params.get(
                'shared_with_scopes'
            )
            if shared_with_scopes:
                for scope_slug in shared_with_scopes.split(','):
                    query_filters |= Q(dataset__shared_with_scopes__slug=scope_slug)
        elif self.action == 'retrieve':
            query_filters |= Q(dataset__shared_with_users=self.request.user)
            query_filters |= Q(dataset__shared_with_scopes__isnull=False)

        return query_filters

    def _model_visibility_filters(self):
        return (
            Q(model__isnull=True)
            | Q(model__owner=self.request.user)
            | Q(model__shared_with_users=self.request.user)
            | Q(model__shared_with_scopes__isnull=False)
        )

    def get_queryset(self, *args, **kwargs):
        return (
            self.model_class.objects
            .filter(self._dataset_visibility_filters() & self._model_visibility_filters())
            .distinct()
        )
