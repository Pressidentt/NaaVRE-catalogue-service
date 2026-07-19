from django.contrib import admin

from . import models


@admin.register(models.DatasetAsset)
class DatasetAssetAdmin(admin.ModelAdmin):
    list_display = [
        '__str__',
        'owner',
        'virtual_lab',
        'created',
        'modified',
    ]
    list_filter = [
        'owner',
        'virtual_lab',
        'shared_with_scopes',
    ]
