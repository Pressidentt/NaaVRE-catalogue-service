# Generated manually for the NaaVRE catalogue service.

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('ml_models', '0001_initial'),
    ]

    operations = [
        migrations.AlterField(
            model_name='mlmodelasset',
            name='weights_file',
            field=models.FileField(blank=True, null=True, upload_to='files/'),
        ),
    ]
