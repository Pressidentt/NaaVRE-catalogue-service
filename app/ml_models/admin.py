from django.contrib import admin

from base_assets.admin import BaseAssetAdmin
from . import models


@admin.register(models.MLModelAsset)
class MLModelAssetAdmin(BaseAssetAdmin):
    pass
