#include <gnuradio-4.0/algorithm/Expression.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <deque>
#include <format>
#include <iterator>
#include <limits>
#include <utility>

#include <exprtk.hpp>

namespace gr::algorithm {

template<ExpressionValueType T>
struct Expression<T>::Compiled : exprtk::vector_access_runtime_check {
    struct Vector {
        std::string            name;
        exprtk::vector_view<T> view;
    };

    std::deque<Vector>      vectors; // ExprTk refers to each view until the expression is destroyed: they never move, and go last
    exprtk::symbol_table<T> table;
    exprtk::expression<T>   expression;
    std::string             vectorAccessError;

    bool handle_runtime_violation(violation_context& context) override {
        if (vectorAccessError.empty()) {
            const auto*            base     = static_cast<const std::byte*>(context.base_ptr);
            const auto             typeSize = static_cast<std::ptrdiff_t>(context.type_size);
            const auto             size     = (static_cast<const std::byte*>(context.end_ptr) - base) / typeSize;
            const auto             index    = (static_cast<const std::byte*>(context.access_ptr) - base) / typeSize;
            const auto             viewData = [](const Vector& candidate) { return static_cast<void*>(candidate.view.data()); };
            const auto             vector   = std::ranges::find(vectors, context.base_ptr, viewData);
            const std::string_view name     = vector != vectors.end() ? std::string_view(vector->name) : std::string_view("unknown");
            vectorAccessError               = std::format("vector access '{}[{}]' outside of [0, {}[ (typesize: {})", name, index, size, typeSize);
        }
        return false; // ExprTk accesses element 0 instead
    }
};

template<ExpressionValueType T>
Expression<T>::Expression() : _compiled(std::make_unique<Compiled>()) {}

template<ExpressionValueType T>
Expression<T>::Expression(Expression&&) noexcept = default;

template<ExpressionValueType T>
Expression<T>& Expression<T>::operator=(Expression&&) noexcept = default;

template<ExpressionValueType T>
Expression<T>::~Expression() = default;

template<ExpressionValueType T>
bool Expression<T>::bindVariable(std::string_view name, T& value) {
    return _compiled->table.add_variable(std::string(name), value);
}

template<ExpressionValueType T>
bool Expression<T>::bindVector(std::string_view name, std::span<T> data, std::size_t capacity) {
    assert(!data.empty() && data.size() <= capacity);
    auto& vector = _compiled->vectors.emplace_back(std::string(name), exprtk::make_vector_view<T>(data.data(), capacity));
    vector.view.set_size(data.size());
    return _compiled->table.add_vector(vector.name, vector.view);
}

template<ExpressionValueType T>
void Expression<T>::rebaseVector(std::string_view name, std::span<T> data) {
    const auto vector = std::ranges::find(_compiled->vectors, name, &Compiled::Vector::name);
    assert(vector != _compiled->vectors.end() && !data.empty());
    vector->view.rebase(data.data());
    [[maybe_unused]] const bool fits = vector->view.set_size(data.size());
    assert(fits);
}

template<ExpressionValueType T>
std::expected<void, gr::Error> Expression<T>::compile(std::string_view source, UnknownIdentifiers unknown, VectorAccess access) {
    exprtk::symbol_table<T>& table = _compiled->table;
    table.add_constants();
    std::vector<std::string> known;
    table.get_variable_list(known);
    _compiled->expression.register_symbol_table(table);

    exprtk::parser<T> parser;
    if (unknown == UnknownIdentifiers::readFromTags) {
        parser.enable_unknown_symbol_resolver();
    }
    if (access == VectorAccess::checked) {
        parser.register_vector_access_runtime_check(*_compiled);
    }
    const std::string text(source);
    if (!parser.compile(text, _compiled->expression)) {
        std::string errors;
        for (std::size_t i = 0UZ; i < parser.error_count(); ++i) {
            const auto error = parser.get_error(i);
            std::format_to(std::back_inserter(errors), "ExprTk Parser Error({:2}):  Position: {:2}\nType: [{:14}] Msg: {}; expression:\n{}\n", i, error.token.position, exprtk::parser_error::to_str(error.mode), error.diagnostic, text);
        }
        return std::unexpected(gr::Error(errors));
    }

    std::vector<std::string> all;
    table.get_variable_list(all);
    _tagFields.clear();
    for (const std::string& name : all) {
        if (!std::ranges::contains(known, name)) {
            T& field = table.get_variable(name)->ref();
            field    = std::numeric_limits<T>::quiet_NaN();
            _tagFields.push_back({.identifier = name, .prefixedKey = std::string(gr::kTagPrefix.view()) + name, .value = &field});
        }
    }
    return {};
}

template<ExpressionValueType T>
T Expression<T>::evaluate() {
    return _compiled->expression.value();
}

template<ExpressionValueType T>
std::string Expression<T>::takeVectorAccessError() {
    return std::exchange(_compiled->vectorAccessError, std::string{});
}

template struct Expression<float>;
template struct Expression<double>;

} // namespace gr::algorithm
