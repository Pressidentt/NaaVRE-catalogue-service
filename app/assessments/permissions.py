from rest_framework import permissions


class IsAssessmentOwnerOrDatasetVisibleReadOnly(permissions.BasePermission):
    """
    Assessments are created by one user, but read access follows the linked
    dataset so sharing updates on the dataset are reflected immediately.
    """

    def has_object_permission(self, request, view, obj):
        if request.method in permissions.SAFE_METHODS:
            dataset = obj.dataset
            dataset_is_visible = (
                dataset.owner == request.user
                or request.user in dataset.shared_with_users.all()
                or dataset.shared_with_scopes.exists()
            )
            if not dataset_is_visible:
                return False
            if obj.assessment_type != obj.COMPATIBILITY or obj.model is None:
                return True
            model = obj.model
            return (
                model.owner == request.user
                or request.user in model.shared_with_users.all()
                or model.shared_with_scopes.exists()
            )

        return obj.owner == request.user
