from rest_framework.routers import DefaultRouter

from . import views

router = DefaultRouter()
router.register(r'ml-models', views.MLModelAssetViewSet, basename='mlmodelasset')
