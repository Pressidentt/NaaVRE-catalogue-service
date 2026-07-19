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
            name='DatasetAsset',
            fields=[
                ('baseasset_ptr', models.OneToOneField(
                    auto_created=True,
                    on_delete=django.db.models.deletion.CASCADE,
                    parent_link=True,
                    primary_key=True,
                    serialize=False,
                    to='base_assets.baseasset',
                )),
                ('data_file', models.FileField(unique=True, upload_to='files/')),
                ('metadata_file', models.FileField(unique=True, upload_to='files/')),
                ('data_type', models.CharField(choices=[('Image', 'Image'), ('Language', 'Language')], default='Language', max_length=100)),
                ('metadata_type', models.CharField(choices=[('Image', 'Image'), ('Language', 'Language')], default='Language', max_length=100)),
            ],
            options={
                'abstract': False,
            },
            bases=('base_assets.baseasset',),
        ),
    ]
