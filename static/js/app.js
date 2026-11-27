/* FraudShield AI - small progressive enhancements */
(function () {
    "use strict";

    const sidebar = document.getElementById("sidebar");
    const toggle = document.getElementById("menuToggle");
    if (toggle && sidebar) {
        toggle.addEventListener("click", function () {
            sidebar.classList.toggle("open");
        });
        document.addEventListener("click", function (event) {
            if (
                window.innerWidth <= 980 &&
                sidebar.classList.contains("open") &&
                !sidebar.contains(event.target) &&
                event.target !== toggle
            ) {
                sidebar.classList.remove("open");
            }
        });
    }

    // Toggle new-customer fields and fill baseline location for known customers.
    const customerSelect = document.getElementById("customer_id");
    if (customerSelect) {
        const newPanel = document.getElementById("new-customer-panel");
        const newId = document.getElementById("new_customer_id");
        const newAge = document.getElementById("customer_age");
        const newGender = document.getElementById("gender");

        function syncCustomerMode(fillLocation) {
            const isNew = customerSelect.value === "__new__";
            if (newPanel) newPanel.hidden = !isNew;
            [newId, newAge, newGender].forEach(function (field) {
                if (field) field.disabled = !isNew;
            });
            if (newId) newId.required = isNew;

            if (!isNew && fillLocation) {
                const option = customerSelect.options[customerSelect.selectedIndex];
                if (!option) return;
                const city = document.getElementById("city");
                const state = document.getElementById("state");
                if (city && option.dataset.city) city.value = option.dataset.city;
                if (state && option.dataset.state) state.value = option.dataset.state;
            }
        }

        customerSelect.addEventListener("change", function () {
            syncCustomerMode(true);
        });
        syncCustomerMode(false);
    }

    // Client-side filter for the behavioural customer table.
    const search = document.getElementById("customerSearch");
    if (search) {
        search.addEventListener("input", function () {
            const query = search.value.toLowerCase();
            document.querySelectorAll("[data-customer-row]").forEach(function (row) {
                row.style.display = row.textContent.toLowerCase().includes(query) ? "" : "none";
            });
        });
    }

    // Confirm destructive actions.
    document.querySelectorAll("form[data-confirm]").forEach(function (form) {
        form.addEventListener("submit", function (event) {
            if (!window.confirm(form.dataset.confirm)) event.preventDefault();
        });
    });
})();
