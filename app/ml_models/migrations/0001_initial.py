# Generated manually for the NaaVRE catalogue service.

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        ('base_assets', '0004_sharingscope_check_in_virtual_labs_and_more'),
    ]

    operations = [
        migrations.CreateModel(
            name='MLModelAsset',
            fields=[
                ('baseasset_ptr', models.OneToOneField(
                    auto_created=True,
                    on_delete=django.db.models.deletion.CASCADE,
                    parent_link=True,
                    primary_key=True,
                    serialize=False,
                    to='base_assets.baseasset',
                )),
                ('model_file', models.FileField(unique=True, upload_to='files/')),
                ('metadata_file', models.FileField(unique=True, upload_to='files/')),
                ('weights_file', models.FileField(blank=True, null=True, upload_to='files/')),
                ('model_type', models.CharField(choices=[('Image', 'Image'), ('Language', 'Language')], default='Language', max_length=100)),
                ('metadata_type', models.CharField(choices=[('Image', 'Image'), ('Language', 'Language')], default='Language', max_length=100)),
                ('version', models.IntegerField(default=1)),
            ],
            options={
                'abstract': False,
            },
            bases=('base_assets.baseasset',),
        ),
    ]
