# Generated manually for the NaaVRE catalogue service.

from django.db import migrations


class Migration(migrations.Migration):

    dependencies = [
        ('ml_models', '0002_alter_mlmodelasset_weights_file'),
    ]

    operations = [
        migrations.RunSQL(
            sql=(
                'ALTER TABLE ml_models_mlmodelasset '
                'DROP CONSTRAINT IF EXISTS ml_models_mlmodelasset_weights_file_key;'
            ),
            reverse_sql=migrations.RunSQL.noop,
        ),
    ]
