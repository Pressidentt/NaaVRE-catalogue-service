# Generated manually for the NaaVRE catalogue service.

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        ('base_assets', '0004_sharingscope_check_in_virtual_labs_and_more'),
        ('datasets', '0001_initial'),
        ('ml_models', '0001_initial'),
    ]

    operations = [
        migrations.CreateModel(
            name='AssessmentAsset',
            fields=[
                ('baseasset_ptr', models.OneToOneField(
                    auto_created=True,
                    on_delete=django.db.models.deletion.CASCADE,
                    parent_link=True,
                    primary_key=True,
                    serialize=False,
                    to='base_assets.baseasset',
                )),
                ('assessment_type', models.CharField(
                    choices=[
                        ('ai_readiness', 'AI readiness'),
                        ('compatibility', 'Compatibility'),
                    ],
                    default='ai_readiness',
                    max_length=100,
                )),
                ('result_file', models.FileField(unique=True, upload_to='files/')),
                ('analyzer_name', models.CharField(max_length=100)),
                ('analyzer_version', models.CharField(blank=True, max_length=50)),
                ('dataset', models.ForeignKey(
                    on_delete=django.db.models.deletion.CASCADE,
                    related_name='assessments',
                    to='datasets.datasetasset',
                )),
                ('model', models.ForeignKey(
                    blank=True,
                    null=True,
                    on_delete=django.db.models.deletion.CASCADE,
                    related_name='assessments',
                    to='ml_models.mlmodelasset',
                )),
            ],
            options={
                'abstract': False,
            },
            bases=('base_assets.baseasset',),
        ),
    ]
